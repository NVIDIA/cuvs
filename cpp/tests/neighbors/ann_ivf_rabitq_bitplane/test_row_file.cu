/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../../src/neighbors/ivf_rabitq/bitplane/row_file.hpp"
#include "../../../src/neighbors/ivf_rabitq/bitplane/row_order.cuh"
#include "../../../src/neighbors/ivf_rabitq/bitplane/search.cuh"
#include "../../../src/neighbors/ivf_rabitq/bitplane/serialize.cuh"
#include "../range_test_utils.cuh"
#include "bitplane_test_data.cuh"
#include "row_file_test_utils.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/util/file_io.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>
#include <gtest/gtest.h>

#include <dirent.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace rt = cuvs::neighbors::range_test;
using cuvs::distance::DistanceType;
using cuvs::util::file_record_reader;

namespace {

/** Deterministic record contents: byte j of record r. */
auto record_byte(int64_t r, uint64_t j) -> uint8_t
{
  return static_cast<uint8_t>((r * 131 + j * 7 + (r >> 3)) & 0xff);
}

auto make_records(int64_t n, uint64_t record_bytes) -> std::vector<uint8_t>
{
  std::vector<uint8_t> v(n * record_bytes);
  for (int64_t r = 0; r < n; r++) {
    for (uint64_t j = 0; j < record_bytes; j++) {
      v[r * record_bytes + j] = record_byte(r, j);
    }
  }
  return v;
}

}  // namespace

/**
 * `read_bin_file_header` reads both cuvs-bench headers (uint32 and uint64), and rejects a size that
 * matches neither header for the element size, and a missing file.
 */
TEST(IvfRabitqRowFile, BinFileHeader)
{
  std::vector<float> rows(10 * 3, 1.0f);
  for (int header : {8, 16}) {
    test::temp_file f("bin_header");
    test::write_bin_file(f.path, rows.data(), 10, 3, sizeof(float), header);
    const auto h = cuvs::util::read_bin_file_header(f.path, sizeof(float));
    EXPECT_EQ(h.n_rows, 10u);
    EXPECT_EQ(h.n_cols, 3u);
    EXPECT_EQ(h.data_offset, uint64_t(header));
    // the same file read as fp16 matches neither header
    EXPECT_THROW(cuvs::util::read_bin_file_header(f.path, sizeof(half)), raft::logic_error);
  }
  EXPECT_THROW(cuvs::util::read_bin_file_header("/nonexistent/rows.fbin", 4), raft::logic_error);
}

/** Plans: aligned, coalesced extents; reads: the requested records, in both I/O modes. */
TEST(IvfRabitqRowFile, PlanAndRead)
{
  const int64_t n       = 5000;
  const uint64_t rb     = 1536;  // 768 fp16 values
  const uint64_t offset = 8;
  const auto records    = make_records(n, rb);
  constexpr uint64_t A  = file_record_reader::kAlignment;
  test::temp_file f("record_reader");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  for (bool direct : {true, false}) {
    file_record_reader reader(f.path, offset, rb, n, direct);
    if (!direct) { EXPECT_FALSE(reader.direct_io()); }
    // three adjacent records share one aligned extent
    {
      const int64_t ids[] = {0, 1, 2};
      const auto p        = reader.make_plan(ids, 3);
      ASSERT_EQ(p.extents.size(), 1u);
      EXPECT_EQ(p.extents[0].file_offset, 0u);
      EXPECT_EQ(p.extents[0].bytes, 2 * A);
      EXPECT_EQ(p.record_offsets, (std::vector<uint64_t>{8, 8 + rb, 8 + 2 * rb}));
    }
    // far apart records: one extent each; the last one ends past the end of the file
    {
      const int64_t ids[] = {0, n - 1};
      const auto p        = reader.make_plan(ids, 2);
      ASSERT_EQ(p.extents.size(), 2u);
      EXPECT_GT(p.extents[1].file_offset + p.extents[1].bytes, offset + n * rb);
      std::vector<uint8_t> out(2 * rb);
      reader.read_records(ids, 2, out.data());
      EXPECT_TRUE(std::equal(out.begin(), out.begin() + rb, records.begin()));
      EXPECT_TRUE(std::equal(out.begin() + rb, out.end(), records.begin() + (n - 1) * rb));
    }
    // random gathers
    std::mt19937_64 rng(direct ? 1 : 2);
    for (int trial = 0; trial < 5; trial++) {
      std::vector<int64_t> ids;
      for (int i = 0; i < 400; i++) {
        ids.push_back(static_cast<int64_t>(rng() % n));
      }
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      const auto p = reader.make_plan(ids.data(), ids.size());
      EXPECT_EQ(p.staging_bytes % A, 0u);
      uint64_t sum = 0;
      for (size_t e = 0; e < p.extents.size(); e++) {
        EXPECT_EQ(p.extents[e].file_offset % A, 0u);
        EXPECT_EQ(p.extents[e].bytes % A, 0u);
        EXPECT_EQ(p.extents[e].staging_offset, sum);
        if (e > 0) {
          // coalesced: extents neither overlap nor touch
          EXPECT_GT(p.extents[e].file_offset,
                    p.extents[e - 1].file_offset + p.extents[e - 1].bytes);
        }
        sum += p.extents[e].bytes;
      }
      EXPECT_EQ(sum, p.staging_bytes);
      std::vector<uint8_t> staging(p.staging_bytes + A);
      auto* aligned =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(staging.data()) + A - 1) / A * A);
      reader.read(p, aligned);
      for (size_t i = 0; i < ids.size(); i++) {
        ASSERT_TRUE(std::equal(aligned + p.record_offsets[i],
                               aligned + p.record_offsets[i] + rb,
                               records.begin() + ids[i] * rb))
          << "record " << ids[i];
      }
    }
    // invalid requests
    const int64_t unsorted[] = {3, 1};
    EXPECT_THROW((void)reader.make_plan(unsorted, 2), raft::logic_error);
    const int64_t out_of_range[] = {n};
    EXPECT_THROW((void)reader.make_plan(out_of_range, 1), raft::logic_error);
    std::vector<uint8_t> misaligned(2 * A);
    const int64_t one[] = {7};
    EXPECT_THROW(reader.read(reader.make_plan(one, 1), misaligned.data() + 1), raft::logic_error);
  }
  // the records are a region of the file: it must be long enough, and may hold more after them
  EXPECT_THROW(file_record_reader(f.path, offset, rb, n + 1), raft::logic_error);
  EXPECT_THROW(file_record_reader(f.path, offset + 1, rb, n), raft::logic_error);
  EXPECT_THROW(file_record_reader("/nonexistent/rows.f16bin", 8, rb, n), raft::logic_error);
  {
    file_record_reader slice(f.path, offset + 100 * rb, rb, 50, /*direct_io=*/true);
    std::vector<int64_t> ids(50);
    std::iota(ids.begin(), ids.end(), int64_t{0});
    std::vector<uint8_t> out(50 * rb);
    slice.read_records(ids.data(), ids.size(), out.data());
    EXPECT_TRUE(std::equal(out.begin(), out.end(), records.begin() + 100 * rb));
  }
}

/**
 * Reads of a gather in parallel: the default reader takes a bounded team of several threads (it
 * keeps several reads in flight), an explicit count bounds it, and one thread reads in order.
 */
TEST(IvfRabitqRowFile, ParallelReads)
{
  const int64_t n    = 4096;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_parallel");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  // every fourth record: one extent each (a record after the 8-byte header spans two blocks)
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < n; i += 4) {
    ids.push_back(i);
  }
  const unsigned def = file_record_reader::default_io_threads();
  EXPECT_GE(def, 16u);
  EXPECT_LE(def, 64u);
  for (unsigned threads : {0u, 1u, 3u}) {
    file_record_reader reader(f.path, 8, rb, n, false, threads);
    EXPECT_EQ(reader.io_threads(), threads == 0 ? def : threads);
    std::vector<uint8_t> out(ids.size() * rb);
    // reads of a gather overlap in time on a team of several threads (retried a few times: the
    // reads of a small file come from the page cache and are short)
    for (int trial = 0; trial < 10; trial++) {
      reader.read_records(ids.data(), ids.size(), out.data());
      if (reader.stats().max_in_flight > 1) { break; }
    }
    for (size_t i = 0; i < ids.size(); i++) {
      ASSERT_TRUE(
        std::equal(out.begin() + i * rb, out.begin() + (i + 1) * rb, records.begin() + ids[i] * rb))
        << "record " << ids[i];
    }
    const auto st = reader.stats();
    // the caller and the reader's threads that took some of the reads (those still waking up when
    // the reads ran out took none)
    EXPECT_LE(st.max_threads, uint64_t(reader.io_threads())) << threads;
    EXPECT_LE(st.max_in_flight, uint64_t(reader.io_threads())) << threads;
    if (reader.io_threads() > 1 && std::thread::hardware_concurrency() > 1) {
      EXPECT_GT(st.max_threads, 1u) << "the reader's threads must read too";
      EXPECT_GT(st.max_in_flight, 1u) << "the reads of a gather must overlap";
    }
  }
}

namespace {

/** Records `ids` of `reader` equal those of `records` (every `rb` bytes). */
void expect_read_records(const file_record_reader& reader,
                         const std::vector<int64_t>& ids,
                         const std::vector<uint8_t>& records,
                         uint64_t rb)
{
  std::vector<uint8_t> out(ids.size() * rb);
  reader.read_records(ids.data(), ids.size(), out.data());
  for (size_t i = 0; i < ids.size(); i++) {
    ASSERT_TRUE(
      std::equal(out.begin() + i * rb, out.begin() + (i + 1) * rb, records.begin() + ids[i] * rb))
      << "record " << ids[i];
  }
}

}  // namespace

namespace {

/** The ids of this process's threads (the entries of /proc/self/task). */
auto thread_ids() -> std::set<long>
{
  std::set<long> ids;
  if (DIR* dir = ::opendir("/proc/self/task")) {
    while (const auto* e = ::readdir(dir)) {
      if (e->d_name[0] != '.') { ids.insert(std::strtol(e->d_name, nullptr, 10)); }
    }
    ::closedir(dir);
  }
  return ids;
}

/**
 * This process's threads once `done(ids)` holds, or after about 2 s (a joined thread can stay in
 * /proc/self/task for a moment after pthread_join returns).
 */
template <typename Done>
auto thread_ids_once(Done done) -> std::set<long>
{
  auto ids = thread_ids();
  for (int i = 0; i < 200 && !done(ids); i++) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    ids = thread_ids();
  }
  return ids;
}

/** `count` record ids from `first`, `stride` apart (one extent each with a stride of 4). */
auto every(int64_t first, int64_t stride, int64_t count) -> std::vector<int64_t>
{
  std::vector<int64_t> ids(count);
  for (int64_t i = 0; i < count; i++) {
    ids[i] = first + i * stride;
  }
  return ids;
}

/** Whether `out` holds records `ids` of `records` (every `rb` bytes). */
auto same_records(const std::vector<uint8_t>& out,
                  const std::vector<int64_t>& ids,
                  const std::vector<uint8_t>& records,
                  uint64_t rb) -> bool
{
  for (size_t i = 0; i < ids.size(); i++) {
    if (!std::equal(
          out.begin() + i * rb, out.begin() + (i + 1) * rb, records.begin() + ids[i] * rb)) {
      return false;
    }
  }
  return true;
}

}  // namespace

/**
 * A reader's threads (io_threads - 1 of them) start on its first gather of several reads and end
 * with it; gathers of every size in between, growing and shrinking, start and end none (a team per
 * gather would start threads whenever a gather has more reads than the one before).
 */
TEST(IvfRabitqRowFile, ReaderThreadsStartOnceAndEndWithTheReader)
{
  const int64_t n    = 4096;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_threads");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  constexpr unsigned kThreads = 6;
  const auto before           = thread_ids();
  {
    file_record_reader reader(f.path, 8, rb, n, false, kThreads);
    EXPECT_EQ(thread_ids(), before) << "a reader starts no thread before its first gather";
    expect_read_records(reader, every(5, 4, 1), records, rb);  // one read: the caller alone
    EXPECT_EQ(thread_ids(), before) << "a gather of one read starts no thread";
    expect_read_records(reader, every(0, 4, 512), records, rb);
    const auto started = thread_ids();
    EXPECT_EQ(started.size(), before.size() + kThreads - 1);
    for (const int64_t reads : {2, 40, 3, 64, 2, 17, 1000, 5, 1, 900}) {
      expect_read_records(reader, every(7, 4, reads), records, rb);
      EXPECT_EQ(thread_ids(), started) << "a gather of " << reads << " reads";
    }
  }
  EXPECT_EQ(thread_ids_once([&](const std::set<long>& ids) { return ids == before; }), before)
    << "the reader's threads end with it";
}

/**
 * Concurrent gathers on one reader (8 host threads, gathers of 1 to 600 reads) read the right
 * records, and share the reader's threads: they start none of their own.
 */
TEST(IvfRabitqRowFile, ConcurrentGathersShareTheReaderThreads)
{
  const int64_t n    = 4096;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_concurrent");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  constexpr unsigned kThreads = 8;
  file_record_reader reader(f.path, 8, rb, n, false, kThreads);
  const auto before = thread_ids();
  std::atomic<int64_t> wrong{0}, gathers{0};
  std::vector<std::thread> callers;
  for (int c = 0; c < 8; c++) {
    callers.emplace_back([&, c] {
      std::mt19937_64 rng(100 + c);
      for (int g = 0; g < 30; g++) {
        const auto stride = static_cast<int64_t>(1 + rng() % 8);
        const auto count  = static_cast<int64_t>(1 + rng() % std::min<int64_t>(600, n / stride));
        const auto first =
          static_cast<int64_t>(rng() % static_cast<uint64_t>(n - (count - 1) * stride));
        const auto ids = every(first, stride, count);
        std::vector<uint8_t> out(ids.size() * rb);
        reader.read_records(ids.data(), ids.size(), out.data());
        if (!same_records(out, ids, records, rb)) { wrong++; }
        gathers++;
      }
    });
  }
  for (auto& t : callers) {
    t.join();
  }
  EXPECT_EQ(wrong.load(), 0);
  EXPECT_EQ(gathers.load(), 240);
  const auto after = thread_ids_once(
    [&](const std::set<long>& ids) { return ids.size() == before.size() + kThreads - 1; });
  EXPECT_EQ(after.size(), before.size() + kThreads - 1)
    << "concurrent gathers start no thread of their own";
  EXPECT_LE(reader.stats().max_threads, uint64_t{kThreads});
}

/**
 * Gathers from inside an OpenMP region (where a nested OpenMP team would have one thread) read
 * the right records, and the reader's threads read them too.
 */
TEST(IvfRabitqRowFile, GathersFromAnOpenMPRegion)
{
#ifndef _OPENMP
  GTEST_SKIP() << "built without OpenMP";
#else
  const int64_t n    = 4096;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_openmp");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  file_record_reader reader(f.path, 8, rb, n, false, 4);
  const auto ids   = every(0, 4, 1000);
  const int levels = omp_get_max_active_levels();
  omp_set_max_active_levels(1);
  std::atomic<int64_t> wrong{0};
#pragma omp parallel num_threads(2)
  {
    for (int trial = 0; trial < 5; trial++) {
      std::vector<uint8_t> out(ids.size() * rb);
      reader.read_records(ids.data(), ids.size(), out.data());
      if (!same_records(out, ids, records, rb)) { wrong++; }
    }
  }
  omp_set_max_active_levels(levels);
  EXPECT_EQ(wrong.load(), 0);
  if (std::thread::hardware_concurrency() > 1) {
    EXPECT_GT(reader.stats().max_threads, 1u) << "the reader's threads read inside the region too";
  }
#endif
}

/**
 * A read that fails (here past the end of a file that shrank) fails its gather once every other
 * read of the gather is done, and the reader serves the gathers after it.
 */
TEST(IvfRabitqRowFile, AFailedReadFailsItsGatherAfterTheOtherReads)
{
  const int64_t n    = 4096;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_failure");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  file_record_reader reader(f.path, 8, rb, n, false, 4);
  expect_read_records(reader, every(0, 4, 512), records, rb);  // the reader's threads start
  // the file keeps its first half: the reads of the second half find its end
  ASSERT_EQ(::truncate(f.path.c_str(), static_cast<off_t>(8 + (n / 2) * rb)), 0);
  const auto across = every(0, 4, n / 4);
  std::vector<uint8_t> out(across.size() * rb);
  EXPECT_THROW(reader.read_records(across.data(), across.size(), out.data()), raft::logic_error);
  expect_read_records(reader, every(1, 4, 400), records, rb);
  EXPECT_THROW(reader.read_records(across.data(), across.size(), out.data()), raft::logic_error);
  expect_read_records(reader, every(2, 4, 300), records, rb);
}

/**
 * A small gather is not starved by large ones: the reader's threads read part of it while large
 * gathers run. One host thread reads large gathers (8,192 reads of 8 KiB) back to back through a
 * reader of 8 threads; another reads one small gather (32 extents of 1 MiB) alternately through
 * that reader and through a reader of one thread, at least 20 times each, and the median through
 * the first must be under 0.9 of the median through the second. Without the reader's threads both
 * are one caller thread reading the same extents under the same load, so only the reader's threads
 * reading some of the small gather make it faster; a reader that served it only between large
 * gathers fails. Both medians come from the same window, so leftovers of other tests (page cache,
 * clocks, load) move them alike. Skipped below 16 hardware threads, where nine busy threads leave
 * the bound to other load and memory bandwidth.
 */
TEST(IvfRabitqRowFile, ASmallGatherIsNotStarvedByLargeOnes)
{
  if (std::thread::hardware_concurrency() < 16) {
    GTEST_SKIP()
      << "fewer than 16 hardware threads: nine busy threads leave the bound to other load "
         "and memory bandwidth";
  }
  const int64_t n    = 32768;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_fairness");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  file_record_reader reader(f.path, 8, rb, n, false, 8);
  file_record_reader alone(f.path, 8, rb, n, false, 1);
  const auto large = every(2, 4, n / 4);
  std::vector<int64_t> small;  // 32 runs of 256 records, 1,024 records apart
  for (int64_t r = 0; r < 32; r++) {
    for (int64_t i = 0; i < 256; i++) {
      small.push_back(r * 1024 + i);
    }
  }
  using clock = std::chrono::steady_clock;
  std::vector<uint8_t> out_large(large.size() * rb), out_small(small.size() * rb);
  auto timed =
    [&](const file_record_reader& rd, const std::vector<int64_t>& ids, std::vector<uint8_t>& out) {
      const auto t0 = clock::now();
      rd.read_records(ids.data(), ids.size(), out.data());
      return std::chrono::duration<double>(clock::now() - t0).count();
    };
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  timed(reader, large, out_large);  // the threads start, the pages are cached
  timed(alone, small, out_small);
  std::atomic<bool> stop{false};
  std::atomic<int64_t> large_done{0}, large_wrong{0};
  // the large gathers back to back, read into one staging buffer (no copy out between them) and
  // checked on the first, every 16th and the last: a large gather is in flight almost all the
  // time the small ones are timed. The plan and its staging (aligned, of the plan's size) are made
  // before the timing starts.
  const auto plan = reader.make_plan(large.data(), large.size());
  std::unique_ptr<char, decltype(&std::free)> staging(
    static_cast<char*>(std::aligned_alloc(file_record_reader::kAlignment, plan.staging_bytes)),
    &std::free);
  ASSERT_TRUE(staging != nullptr) << "out of host memory for the large gathers' staging";
  std::thread big([&] {
    auto check = [&] {
      for (size_t i = 0; i < large.size(); i++) {
        if (std::memcmp(
              staging.get() + plan.record_offsets[i], records.data() + large[i] * rb, rb) != 0) {
          large_wrong++;
          return;
        }
      }
    };
    while (!stop.load()) {
      reader.read(plan, staging.get());
      if (large_done.load() % 16 == 0) { check(); }
      large_done++;
    }
    check();
  });
  // the small gather through both readers in turn, beside the large gathers; which goes first
  // alternates, so that neither always follows the other
  std::vector<double> beside, alone_beside;
  int64_t small_wrong = 0;
  for (int64_t i = 0; beside.size() < 20 || large_done.load() < 20; i++) {
    for (int64_t k = 0; k < 2; k++) {
      const bool pooled            = (i + k) % 2 == 0;
      const file_record_reader& rd = pooled ? reader : alone;
      (pooled ? beside : alone_beside).push_back(timed(rd, small, out_small));
      if (!same_records(out_small, small, records, rb)) { small_wrong++; }
    }
  }
  stop = true;
  big.join();
  EXPECT_EQ(large_wrong.load(), 0);
  EXPECT_EQ(small_wrong, 0);
  const double small_s = median(beside);
  const double alone_s = median(alone_beside);
  const double ratio   = small_s / alone_s;
  EXPECT_LT(small_s, alone_s * 0.9)
    << "a small gather beside large ones: " << small_s
    << " s; through one thread beside them: " << alone_s << " s; ratio " << ratio << " (bound 0.9)";
}

/**
 * Buffered reads open one descriptor per team thread (with O_NOATIME on an owned file) on the first
 * read and none after, a team of one and O_DIRECT reads use the reader's own, and all close with
 * the reader.
 */
TEST(IvfRabitqRowFile, BufferedReadsOpenADescriptorPerThread)
{
  const int64_t n    = 4096;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_descriptors");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < n; i += 4) {
    ids.push_back(i);
  }
  constexpr unsigned kThreads = 5;
  {
    // the reader's own descriptor; its team's open together on the first buffered read
    auto reader = std::make_unique<file_record_reader>(f.path, 8, rb, n, false, kThreads);
    EXPECT_EQ(test::descriptor_flags(f.path).size(), 1u);
    expect_read_records(*reader, ids, records, rb);
    expect_read_records(*reader, ids, records, rb);  // and no more on later reads
    const auto flags = test::descriptor_flags(f.path);
    EXPECT_EQ(flags.size(), size_t{kThreads} + 1);
#ifdef O_NOATIME
    // the test owns the file, so every team descriptor skips access-time updates
    EXPECT_EQ(
      std::count_if(flags.begin(), flags.end(), [](long fl) { return (fl & O_NOATIME) != 0; }),
      int64_t{kThreads});
#endif
    // the reader cannot move; moving its owner opens and closes nothing
    auto moved = std::move(reader);
    EXPECT_EQ(test::descriptor_flags(f.path).size(), size_t{kThreads} + 1);
    expect_read_records(*moved, ids, records, rb);
  }
  EXPECT_TRUE(test::descriptor_flags(f.path).empty());
  {
    // a team of one reads through the reader's descriptor
    file_record_reader reader(f.path, 8, rb, n, false, 1);
    expect_read_records(reader, ids, records, rb);
    EXPECT_EQ(test::descriptor_flags(f.path).size(), 1u);
  }
  {
    // reads with O_DIRECT go through the reader's O_DIRECT descriptor (where the file system
    // supports it; tmpfs does not, and the reader reads buffered)
    file_record_reader reader(f.path, 8, rb, n, true, kThreads);
    expect_read_records(reader, ids, records, rb);
    EXPECT_EQ(test::descriptor_flags(f.path).size(),
              reader.direct_io() ? size_t{2} : size_t{kThreads} + 1);
  }
  EXPECT_TRUE(test::descriptor_flags(f.path).empty());
}

/**
 * Near the process's descriptor limit a reader opens only the team descriptors that leave the
 * reserve (256 at these limits) free, the other threads share its own, and the reads are the same.
 */
TEST(IvfRabitqRowFile, BufferedReadsLeaveDescriptorsFree)
{
  const int64_t n    = 1024;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_descriptor_limit");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < n; i += 2) {
    ids.push_back(i);
  }
  // a soft limit that leaves room for two team descriptors past the reserve (256 at this limit)
  const auto open  = test::open_descriptors();
  const auto limit = static_cast<rlim_t>(open + 1 + 256 + 2);
  test::descriptor_limit lowered(limit);
  if (!lowered.set || lowered.saved.rlim_cur < limit) {
    GTEST_SKIP() << "cannot set the descriptor limit to " << limit;
  }
  {
    file_record_reader reader(f.path, 8, rb, n, false, 8);
    expect_read_records(reader, ids, records, rb);
    // the reader's descriptor and two of the eight; the other six threads share the reader's
    EXPECT_EQ(test::descriptor_flags(f.path).size(), 3u);
    EXPECT_GE(static_cast<int64_t>(limit) - test::open_descriptors(), 256);
  }
  EXPECT_TRUE(test::descriptor_flags(f.path).empty());
  {
    // at the reserve: no team descriptor, the same records
    test::descriptor_limit tight(static_cast<rlim_t>(test::open_descriptors() + 1 + 256));
    file_record_reader reader(f.path, 8, rb, n, false, 8);
    expect_read_records(reader, ids, records, rb);
    EXPECT_EQ(test::descriptor_flags(f.path).size(), 1u);
  }
  {
    // 32 descriptors from the limit, 64 threads: the process can still open files after a read
    test::descriptor_limit tight(static_cast<rlim_t>(test::open_descriptors() + 32));
    file_record_reader reader(f.path, 8, rb, n, false, 64);
    expect_read_records(reader, ids, records, rb);
    EXPECT_NO_THROW(file_record_reader(f.path, 8, rb, n, false, 64));
    const int fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    EXPECT_GE(fd, 0);
    if (fd >= 0) { ::close(fd); }
  }
  EXPECT_TRUE(test::descriptor_flags(f.path).empty());
}

/**
 * Readers whose first reads start together (the shards of an index) take their team descriptors
 * one reader after another, so together they leave the reserve free.
 */
TEST(IvfRabitqRowFile, ReadersThatOpenAtOnceShareTheDescriptorBudget)
{
  const int64_t n    = 1024;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_concurrent_budget");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < n; i += 2) {
    ids.push_back(i);
  }
  constexpr int kReaders = 8;
  // room for 40 descriptors past the reserve (256 at this limit): the readers' own 8 and 32 of the
  // 8 x 16 their teams ask for
  const auto limit = static_cast<rlim_t>(test::open_descriptors() + 256 + 40);
  test::descriptor_limit lowered(limit);
  if (!lowered.set || lowered.saved.rlim_cur < limit) {
    GTEST_SKIP() << "cannot set the descriptor limit to " << limit;
  }
  {
    std::vector<std::unique_ptr<file_record_reader>> readers;
    for (int r = 0; r < kReaders; r++) {
      readers.push_back(std::make_unique<file_record_reader>(f.path, 8, rb, n, false, 16));
    }
    std::vector<std::vector<uint8_t>> out(kReaders, std::vector<uint8_t>(ids.size() * rb));
    std::atomic<int> ready{0};
    std::vector<std::thread> threads;
    for (int r = 0; r < kReaders; r++) {
      threads.emplace_back([&, r] {
        ready++;
        while (ready.load() < kReaders) {}
        readers[r]->read_records(ids.data(), ids.size(), out[r].data());
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    for (int r = 0; r < kReaders; r++) {
      for (size_t i = 0; i < ids.size(); i++) {
        ASSERT_TRUE(std::equal(
          out[r].begin() + i * rb, out[r].begin() + (i + 1) * rb, records.begin() + ids[i] * rb))
          << "reader " << r << ", record " << ids[i];
      }
    }
    EXPECT_LE(test::descriptor_flags(f.path).size(), size_t{40});
    EXPECT_GE(static_cast<int64_t>(limit) - test::open_descriptors(), 256);
    const int fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
    EXPECT_GE(fd, 0);
    if (fd >= 0) { ::close(fd); }
  }
  EXPECT_TRUE(test::descriptor_flags(f.path).empty());
}

/**
 * Team descriptors opened after the reader's path was replaced or unlinked open the file the reader
 * opened, not whatever the path names.
 */
TEST(IvfRabitqRowFile, BufferedReadsKeepReadingTheFileTheReaderOpened)
{
  const int64_t n    = 512;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  auto other         = records;
  for (auto& b : other) {
    b = static_cast<uint8_t>(~b);
  }
  test::temp_file f("record_reader_replaced");
  test::temp_file g("record_reader_replacement");
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < n; i += 3) {
    ids.push_back(i);
  }
  for (bool unlink : {false, true}) {
    SCOPED_TRACE(unlink ? "unlinked" : "replaced");
    test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
    {
      file_record_reader reader(f.path, 8, rb, n, false, 4);
      if (unlink) {
        ASSERT_EQ(std::remove(f.path.c_str()), 0);
      } else {
        // a file of the same size over the path
        test::write_bin_file(g.path, other.data(), n, rb, 1, 8);
        std::filesystem::rename(g.path, f.path);
      }
      // the team's descriptors open now, on the file the reader opened
      expect_read_records(reader, ids, records, rb);
      EXPECT_EQ(test::descriptor_flags(f.path).size(), 5u);
    }
    EXPECT_TRUE(test::descriptor_flags(f.path).empty());
  }
}

/**
 * When the file has become unreadable by the time the team opens its descriptors, the threads share
 * the reader's and read the right records. Root ignores the mode, so as root the reader runs on a
 * thread with another file system user id, which drops CAP_DAC_OVERRIDE.
 */
TEST(IvfRabitqRowFile, BufferedReadsShareTheDescriptorWhereTheyCannotOpenTheirOwn)
{
  const int64_t n    = 256;
  const uint64_t rb  = 4096;
  const auto records = make_records(n, rb);
  test::temp_file f("record_reader_unreadable");
  test::write_bin_file(f.path, records.data(), n, rb, 1, 8);
  ASSERT_EQ(::chmod(f.path.c_str(), 0644), 0);
  std::vector<int64_t> ids;
  for (int64_t i = 0; i < n; i += 2) {
    ids.push_back(i);
  }
  size_t open_files = 0;
  bool readable     = true;
  auto body         = [&](bool root) {
    if (::access(f.path.c_str(), R_OK) != 0 && !root) {
      readable = false;
      return;
    }
    const int probe = ::open(f.path.c_str(), O_RDONLY | O_CLOEXEC);  // with the thread's ids
    if (probe < 0) {
      readable = false;  // TMPDIR is not reachable with these ids
      return;
    }
    ::close(probe);
    file_record_reader reader(f.path, 8, rb, n, false, 4);
    if (root) { ::setfsuid(0); }
    EXPECT_EQ(::chmod(f.path.c_str(), 0), 0);
    if (root) { ::setfsuid(65534); }
    expect_read_records(reader, ids, records, rb);
    open_files = test::descriptor_flags(f.path).size();
    if (root) { ::setfsuid(0); }
    EXPECT_EQ(::chmod(f.path.c_str(), 0644), 0);
    if (root) { ::setfsuid(65534); }
  };
  if (::geteuid() == 0) {
    if (!test::run_with_fsuid(65534, [&] { body(true); })) { GTEST_SKIP() << "cannot set fsuid"; }
  } else {
    body(false);
  }
  if (!readable) { GTEST_SKIP() << "the temporary directory is not readable for this test"; }
  EXPECT_EQ(open_files, 1u);
  EXPECT_TRUE(test::descriptor_flags(f.path).empty());
}

/**
 * Where O_NOATIME is not allowed (neither the file's owner nor CAP_FOWNER), the team descriptors
 * open without it and the reads succeed.
 */
TEST(IvfRabitqRowFile, BufferedReadsWithoutTheRightToSkipAccessTimes)
{
#ifndef O_NOATIME
  GTEST_SKIP() << "no O_NOATIME on this platform";
#else
  // O_NOATIME needs the file's owner or CAP_FOWNER (otherwise EPERM). Root reads its own file on a
  // thread with another file system user id, which drops CAP_FOWNER; anyone else reads a
  // world-readable file of another user's, /etc/passwd as records of one byte.
  std::string path;
  uint64_t rb = 0, n = 0;
  std::vector<uint8_t> expected;
  std::optional<test::temp_file> f;
  const bool root = ::geteuid() == 0;
  if (root) {
    rb = 512;
    n  = 256;
    f.emplace("record_reader_noatime");
    path     = f->path;
    expected = make_records(int64_t(n), rb);
    test::write_bin_file(path, expected.data(), n, rb, 1, 0);
    ASSERT_EQ(::chmod(path.c_str(), 0644), 0);
  } else {
    struct stat st{};
    path = "/etc/passwd";
    if (::stat(path.c_str(), &st) != 0 || st.st_uid == ::geteuid() || st.st_size == 0 ||
        ::access(path.c_str(), R_OK) != 0) {
      GTEST_SKIP() << "no readable file of another user's";
    }
    rb = 1;
    n  = static_cast<uint64_t>(st.st_size);
    std::ifstream in(path, std::ios::binary);
    expected.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    ASSERT_EQ(expected.size(), n);
  }
  std::vector<int64_t> ids(n);
  std::iota(ids.begin(), ids.end(), int64_t{0});
  std::vector<uint8_t> out(n * rb);
  std::vector<long> flags;
  std::string error;
  bool readable = true;
  auto body     = [&] {
    const int probe = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (probe < 0) {
      readable = false;  // TMPDIR is not reachable with these ids
      return;
    }
    ::close(probe);
    try {
      file_record_reader reader(path, 0, rb, n, false, 3);
      reader.read_records(ids.data(), ids.size(), out.data());
      flags = test::descriptor_flags(path);
    } catch (const std::exception& e) {
      error = e.what();
    }
  };
  if (root) {
    if (!test::run_with_fsuid(65534, body)) { GTEST_SKIP() << "cannot set fsuid"; }
  } else {
    body();
  }
  if (!readable) { GTEST_SKIP() << "the temporary directory is not readable for this test"; }
  ASSERT_TRUE(error.empty()) << error;
  EXPECT_EQ(out, expected);
  // the reader's descriptor and its team's three, which opened again without O_NOATIME
  ASSERT_EQ(flags.size(), 4u);
  for (long fl : flags) {
    EXPECT_EQ(fl & O_NOATIME, 0);
  }
  EXPECT_TRUE(test::descriptor_flags(path).empty());
#endif
}

class IvfRabitqRowFileIndexTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    data_    = test::clustered_data(n_, dim_, 10, 5);
    queries_ = std::vector<float>(data_.begin(), data_.begin() + nq_ * dim_);
    for (auto& v : queries_) {
      v += 0.01f;
    }
    d_data_           = test::to_device(res_, data_, n_, dim_);
    d_queries_        = test::to_device(res_, queries_, nq_, dim_);
    auto dist         = rt::brute_force_distances<float>(res_,
                                                 d_data_.data_handle(),
                                                 n_,
                                                 d_queries_.data_handle(),
                                                 nq_,
                                                 dim_,
                                                 DistanceType::L2Expanded);
    radii_            = rt::kth_radii(dist, n_, nq_, DistanceType::L2Expanded, 100);
    d_radii_          = test::to_device(res_, radii_);
    ip_.metric        = DistanceType::L2Expanded;
    ip_.n_lists       = 32;
    ip_.bits_per_dim  = 6;
    ip_.device_levels = 1;  // the refine levels read pinned host levels
    ip_.id_map        = memory_placement::host;
    index_.emplace(build(res_, ip_, raft::make_const_mdspan(d_data_.view())));
    test::write_bin_file(file_.path, data_.data(), n_, dim_, sizeof(float), 8);
  }

  auto search(raft::resources const& res, bool exact) -> rt::host_csr
  {
    range_search_params sp;
    sp.exact = exact;
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq_, n_);
    range_search(res,
                 sp,
                 *index_,
                 raft::make_const_mdspan(d_queries_.view()),
                 raft::make_const_mdspan(d_radii_.view()),
                 std::nullopt,
                 csr);
    return rt::to_host_csr(res, csr);
  }

  raft::resources res_;
  int64_t n_ = 6000, nq_ = 40;
  uint32_t dim_ = 96;
  std::vector<float> data_, queries_, radii_;
  raft::device_matrix<float, int64_t> d_data_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_matrix<float, int64_t> d_queries_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_vector<float, int64_t> d_radii_ = raft::make_device_vector<float, int64_t>(res_, 0);
  bitplane_index_params ip_;
  std::optional<bitplane_index<float, int64_t>> index_;
  test::temp_file file_{"ivf_rabitq_row_file_index"};
};

/**
 * Rows read from a file give the answers of device rows, approximate and exact; the path is not
 * serialized, and a deserialized index answers the same once given the file again.
 */
TEST_F(IvfRabitqRowFileIndexTest, FileRowsMatchDeviceRows)
{
  const auto approx = search(res_, false);
  const auto exact  = search(res_, true);
  index_->update_rows(res_, row_file{file_.path, 8});
  rt::expect_identical(search(res_, false), approx);
  rt::expect_identical(search(res_, true), exact);
  // the path is not serialized; a deserialized index takes a file again
  std::stringstream ss;
  serialize(res_, ss, *index_);
  bitplane_index<float, int64_t> loaded(res_);
  deserialize(res_, ss, &loaded);
  EXPECT_FALSE(loaded.rows().has_value());
  EXPECT_EQ(loaded.row_file_data(), nullptr);
  EXPECT_EQ(loaded.row_fingerprint(), index_->row_fingerprint());
  loaded.update_rows(res_, row_file{file_.path, 8, io_mode::direct});
  index_.emplace(std::move(loaded));
  rt::expect_identical(search(res_, true), exact);
}

/**
 * With rows in a file, a cap without exact counts reads fewer rows: a query that holds max_k
 * decided pairs takes no rows from the file, and the capped rows are pairs of the answer.
 */
TEST_F(IvfRabitqRowFileIndexTest, MaxKReadsFewerFileRows)
{
  const auto full = search(res_, false);
  index_->update_rows(res_, row_file{file_.path, 8});
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  range_search_params p;
  auto all = detail::bitplane::trace_range_search(res_, p, *index_, qv, rv);
  p.max_k  = 1;
  auto cut = detail::bitplane::trace_range_search(res_, p, *index_, qv, rv);
  ASSERT_GT(all.file_rows, 0);
  EXPECT_LT(cut.file_rows, all.file_rows / 2);
  p.exact_totals = true;
  EXPECT_EQ(detail::bitplane::trace_range_search(res_, p, *index_, qv, rv).file_rows,
            all.file_rows);
  p.exact_totals = false;
  auto csr       = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, nq_, n_);
  range_search(res_, p, *index_, qv, rv, std::nullopt, csr);
  auto got = rt::to_host_csr(res_, csr);
  for (int64_t q = 0; q < nq_; q++) {
    const int64_t total = full.offsets[q + 1] - full.offsets[q];
    ASSERT_EQ(got.offsets[q + 1] - got.offsets[q], std::min<int64_t>(total, 1)) << q;
    if (total > 0) {
      const auto id = got.indices[got.offsets[q]];
      EXPECT_TRUE(std::find(full.indices.begin() + full.offsets[q],
                            full.indices.begin() + full.offsets[q + 1],
                            id) != full.indices.begin() + full.offsets[q + 1])
        << q;
    }
  }
}

/**
 * The best pairs with rows in a file, in every io_mode: the same rows as with device rows (the
 * uncapped exact-mode answer ranked). Only the pairs that can be among the best read their file
 * rows, under half of what exact mode reads; with exact counts, between the two.
 */
TEST_F(IvfRabitqRowFileIndexTest, SelectBestFromFileRows)
{
  const auto qv = raft::make_const_mdspan(d_queries_.view());
  const auto rv = raft::make_const_mdspan(d_radii_.view());
  range_search_params p;
  p.select         = cuvs::neighbors::range_select::best;
  p.max_k          = 5;
  auto search_best = [&]() {
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, nq_, n_);
    range_search(res_, p, *index_, qv, rv, std::nullopt, csr);
    return rt::to_host_csr(res_, csr);
  };
  const auto in_memory = search_best();
  rt::expect_identical(in_memory, rt::best_rows(search(res_, true), 5, DistanceType::L2Expanded));
  for (auto mode : {io_mode::pinned, io_mode::direct, io_mode::buffered}) {
    index_->update_rows(res_, row_file{file_.path, 8, mode});
    rt::expect_identical(search_best(), in_memory);
  }
  // the rows read: those of the pairs that can be among the best, not every accepted pair's
  range_search_params ex;
  ex.exact          = true;
  const auto best_t = detail::bitplane::trace_range_search(res_, p, *index_, qv, rv);
  const auto ex_t   = detail::bitplane::trace_range_search(res_, ex, *index_, qv, rv);
  EXPECT_LT(best_t.file_rows * 2, ex_t.file_rows);
  p.exact_totals   = true;  // the undecided pairs are still read, the accepted ones are not
  const auto tot_t = detail::bitplane::trace_range_search(res_, p, *index_, qv, rv);
  EXPECT_LE(tot_t.file_rows, ex_t.file_rows);
  EXPECT_GE(tot_t.file_rows, best_t.file_rows);
}

/**
 * Attaching a row file checks it: a wrong offset, size, element type, invalid io_mode or other rows
 * (the fingerprint) is rejected, and a failed attach keeps the rows attached before it.
 */
TEST_F(IvfRabitqRowFileIndexTest, RejectsWrongFiles)
{
  // every mode checks the size and the fingerprint (pinned reads the rows first)
  for (auto mode : {io_mode::pinned, io_mode::direct}) {
    EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 16, mode}), raft::logic_error);
    EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 4, mode}), raft::logic_error);
  }
  EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 8, static_cast<io_mode>(3)}),
               raft::logic_error);
  // missing, rows past the end of the file, a misaligned offset, truncated
  EXPECT_THROW(index_->update_rows(res_, row_file{"/nonexistent/rows.fbin", 8}), raft::logic_error);
  EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 16}), raft::logic_error);
  EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 6}), raft::logic_error);
  // a wrong offset within the file: the fingerprint check
  EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 4}), raft::logic_error);
  EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 0}), raft::logic_error);
  {
    test::temp_file truncated("ivf_rabitq_truncated");
    test::write_bin_file(truncated.path, data_.data(), n_ - 1, dim_, sizeof(float), 8);
    EXPECT_THROW(index_->update_rows(res_, row_file{truncated.path, 8}), raft::logic_error);
  }
  // the right size, but fp16 rows for a float index (the same bytes as twice the rows)
  {
    std::vector<half> h(2 * data_.size());
    for (size_t i = 0; i < h.size(); i++) {
      h[i] = __float2half(data_[i % data_.size()]);
    }
    test::temp_file wrong_dtype("ivf_rabitq_wrong_dtype");
    test::write_bin_file(wrong_dtype.path, h.data(), 2 * n_, dim_, sizeof(half), 8);
    EXPECT_THROW(index_->update_rows(res_, row_file{wrong_dtype.path, 8}), raft::logic_error);
  }
  // the right size and type, but other rows: the fingerprint check
  {
    auto other = data_;
    other[0] += 1.0f;  // row 0 is always sampled
    test::temp_file changed("ivf_rabitq_changed");
    test::write_bin_file(changed.path, other.data(), n_, dim_, sizeof(float), 8);
    EXPECT_THROW(index_->update_rows(res_, row_file{changed.path, 8}), raft::logic_error);
    auto shuffled = data_;
    std::rotate(shuffled.begin(), shuffled.begin() + dim_, shuffled.end());
    test::write_bin_file(changed.path, shuffled.data(), n_, dim_, sizeof(float), 8);
    EXPECT_THROW(index_->update_rows(res_, row_file{changed.path, 8}), raft::logic_error);
  }
  // a failed attach leaves the rows attached before it
  EXPECT_TRUE(index_->rows().has_value());
}

/**
 * Every io_mode of a row file gives the answers, statuses and counts of device rows: byte for byte
 * uncapped (approximate and exact), and under a result cap with exact counts the same statuses,
 * counts and row sizes (a capped row holds any max_k of the query's pairs). `pinned` attaches the
 * index's own copy of the rows (`rows()`), the other modes the file.
 */
TEST_F(IvfRabitqRowFileIndexTest, IoModesGiveIdenticalAnswersAndStatuses)
{
  struct answer {
    rt::host_csr csr;
    std::vector<cuvs::neighbors::range_status> status;
    std::vector<int64_t> totals;
  };
  auto run = [&](bool exact, int64_t max_k) {
    range_search_params sp;
    sp.exact        = exact;
    sp.max_k        = max_k;
    sp.exact_totals = max_k > 0;
    auto status     = raft::make_device_vector<cuvs::neighbors::range_status, int64_t>(res_, nq_);
    auto totals     = raft::make_device_vector<int64_t, int64_t>(res_, nq_);
    sp.query_status = status.view();
    sp.total_neighbors = totals.view();
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, nq_, n_);
    range_search(res_,
                 sp,
                 *index_,
                 raft::make_const_mdspan(d_queries_.view()),
                 raft::make_const_mdspan(d_radii_.view()),
                 std::nullopt,
                 csr);
    answer a{rt::to_host_csr(res_, csr),
             std::vector<cuvs::neighbors::range_status>(nq_),
             std::vector<int64_t>(nq_)};
    raft::copy(a.status.data(), status.data_handle(), nq_, raft::resource::get_cuda_stream(res_));
    raft::copy(a.totals.data(), totals.data_handle(), nq_, raft::resource::get_cuda_stream(res_));
    raft::resource::sync_stream(res_);
    return a;
  };
  const std::vector<std::pair<bool, int64_t>> cases{{false, 0}, {true, 0}, {false, 1}};
  std::vector<answer> expected;
  for (const auto& [exact, max_k] : cases) {
    expected.push_back(run(exact, max_k));
  }
  for (auto mode : {io_mode::pinned, io_mode::buffered, io_mode::direct}) {
    SCOPED_TRACE(static_cast<int>(mode));
    index_->update_rows(res_, row_file{file_.path, 8, mode});
    EXPECT_EQ(index_->rows().has_value(), mode == io_mode::pinned);
    EXPECT_EQ(index_->row_file_data() == nullptr, mode == io_mode::pinned);
    if (mode == io_mode::buffered) { EXPECT_FALSE(index_->row_file_data()->reader.direct_io()); }
    for (size_t c = 0; c < cases.size(); c++) {
      SCOPED_TRACE(c);
      const auto got = run(cases[c].first, cases[c].second);
      if (cases[c].second == 0) {
        rt::expect_identical(got.csr, expected[c].csr);
      } else {
        EXPECT_EQ(got.csr.offsets, expected[c].csr.offsets);
      }
      EXPECT_EQ(got.status, expected[c].status);
      EXPECT_EQ(got.totals, expected[c].totals);
    }
  }
  // the device rows again: the pinned copy is freed
  index_->update_rows(res_, raft::make_const_mdspan(d_data_.view()));
  rt::expect_identical(run(true, 0).csr, expected[1].csr);
}

/**
 * An index built from a range of rows reads them in place from a larger file (the whole dataset,
 * as one shard of it would): at the range's offset, with rows before and after it.
 */
TEST_F(IvfRabitqRowFileIndexTest, RowsOfALargerFile)
{
  const auto exact     = search(res_, true);
  const int64_t before = 1000, after = 777;
  auto other = test::clustered_data(before + after, dim_, 10, 9);
  std::vector<float> all(other.begin(), other.begin() + before * dim_);
  all.insert(all.end(), data_.begin(), data_.end());
  all.insert(all.end(), other.begin() + before * dim_, other.end());
  test::temp_file larger("ivf_rabitq_larger");
  test::write_bin_file(larger.path, all.data(), before + n_ + after, dim_, sizeof(float), 8);
  const uint64_t offset = cuvs::util::read_bin_file_header(larger.path, sizeof(float)).data_offset +
                          uint64_t(before) * dim_ * sizeof(float);
  for (auto mode : {io_mode::pinned, io_mode::buffered, io_mode::direct}) {
    index_->update_rows(res_, row_file{larger.path, offset, mode});
    rt::expect_identical(search(res_, true), exact);
  }
  // the rows of the range next to it are not the index's
  EXPECT_THROW(index_->update_rows(res_, row_file{larger.path, offset - dim_ * sizeof(float)}),
               raft::logic_error);
  EXPECT_THROW(index_->update_rows(res_, row_file{larger.path, offset + dim_ * sizeof(float)}),
               raft::logic_error);
}

/**
 * A call's internal batches share rows, and the call reads each of them once: in internal batches
 * of 4 queries it reads as many rows as in one batch, fewer than calls of 4 queries each, and gives
 * the same answer.
 */
TEST_F(IvfRabitqRowFileIndexTest, OneGatherPerCall)
{
  for (auto mode : {io_mode::direct, io_mode::buffered}) {
    index_->update_rows(res_, row_file{file_.path, 8, mode});
    const auto& reader = index_->row_file_data()->reader;
    auto run           = [&](int64_t first, int64_t n, int64_t max_batch) {
      range_search_params sp;
      sp.exact     = true;
      sp.max_batch = max_batch;
      auto csr     = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, n, n_);
      range_search(
        res_,
        sp,
        *index_,
        raft::make_device_matrix_view<const float, int64_t>(
          d_queries_.data_handle() + first * dim_, n, dim_),
        raft::make_device_vector_view<const float, int64_t>(d_radii_.data_handle() + first, n),
        std::nullopt,
        csr);
      return rt::to_host_csr(res_, csr);
    };
    const auto r0  = reader.stats().records;
    const auto one = run(0, nq_, 0);
    const auto r1  = reader.stats().records;
    const auto got = run(0, nq_, 4);
    const auto r2  = reader.stats().records;
    rt::expect_identical(got, one);
    EXPECT_EQ(r2 - r1, r1 - r0) << "a call reads each row once";
    for (int64_t q = 0; q < nq_; q += 4) {
      run(q, std::min<int64_t>(4, nq_ - q), 0);
    }
    EXPECT_GT(reader.stats().records - r2, r1 - r0) << "the queries must share rows";
  }
}

/**
 * The shape of an IvfRabitqRowFileWindow test: `n` rows of `dim` dimensions in `clusters` clusters
 * and `n_lists` lists, `nq` queries (row `i % n` moved by 0.01), the workspace of the file-row
 * call, and the band capacity (0: the default). The tests run at their full shapes and at small
 * ones (IvfRabitqRowFileWindowSmall: 256 dimensions, at most 4,096 queries, a 4 MiB workspace) that
 * take the same window, budget, release and shrink paths, and finish under racecheck. The small
 * shapes set a band capacity: the default's 2^14 pairs per query would leave a 4 MiB workspace
 * batches of a few queries.
 */
struct window_shape {
  int64_t n;
  int64_t nq;
  uint32_t dim;
  uint32_t n_lists;
  uint32_t clusters;
  size_t workspace;
  int64_t band_capacity;
};

/** The rows and queries of a window test, on the device, and the queries' distances to the rows. */
struct window_case {
  std::vector<float> data;
  raft::device_matrix<float, int64_t> d_data;
  raft::device_matrix<float, int64_t> d_queries;
  std::vector<double> dist;

  window_case(raft::resources const& res, const window_shape& s)
    : data(test::clustered_data(s.n, s.dim, s.clusters, 5)),
      d_data(test::to_device(res, data, s.n, s.dim)),
      d_queries(raft::make_device_matrix<float, int64_t>(res, 0, s.dim))
  {
    std::vector<float> queries(s.nq * s.dim);
    for (int64_t i = 0; i < s.nq; i++) {
      for (uint32_t j = 0; j < s.dim; j++) {
        queries[i * s.dim + j] = data[(i % s.n) * s.dim + j] + 0.01f;
      }
    }
    d_queries = test::to_device(res, queries, s.nq, s.dim);
    dist      = rt::brute_force_distances<float>(res,
                                            d_data.data_handle(),
                                            s.n,
                                            d_queries.data_handle(),
                                            s.nq,
                                            s.dim,
                                            DistanceType::L2Expanded);
  }
};

/**
 * A call of many queries at a large dimension under a small workspace: the deferred exact level's
 * window of prepared queries (4 x padded_dim + 24 bytes each: 64 MiB at the full shape, 2 MiB at
 * the small one, 8 and 2 times the budget) and its pending pairs stay within a quarter of the free
 * workspace (the peak share the call records), so the call succeeds, in several windows, and gives
 * the answer of device rows.
 */
void many_queries_under_a_small_workspace(const window_shape& s)
{
  raft::resources res;
  const window_case c(res, s);
  auto d_radii =
    test::to_device(res, rt::kth_radii(c.dist, s.n, s.nq, DistanceType::L2Expanded, 10));
  bitplane_index_params ip;
  ip.metric       = DistanceType::L2Expanded;
  ip.n_lists      = s.n_lists;
  ip.bits_per_dim = 4;
  ip.level_bits   = {2, 2};
  auto index      = build(res, ip, raft::make_const_mdspan(c.d_data.view()));
  test::temp_file file("ivf_rabitq_window");
  test::write_bin_file(file.path, c.data.data(), s.n, s.dim, sizeof(float), 8);
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, s.workspace);
  for (bool exact : {false, true}) {
    SCOPED_TRACE(exact);
    range_search_params sp;
    sp.exact         = exact;
    sp.band_capacity = s.band_capacity;
    auto run         = [&](raft::resources const& r) {
      auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, s.nq, s.n);
      range_search(r,
                   sp,
                   index,
                   raft::make_const_mdspan(c.d_queries.view()),
                   raft::make_const_mdspan(d_radii.view()),
                   std::nullopt,
                   csr);
      return rt::to_host_csr(r, csr);
    };
    index.update_rows(res, raft::make_const_mdspan(c.d_data.view()));
    const auto expected = run(res);
    index.update_rows(res, row_file{file.path, 8, io_mode::direct});
    detail::bitplane::last_deferred_stats() = {};
    rt::expect_identical(run(small), expected);
    // the window and the pending pairs stayed within their budget, in several windows
    const auto st = detail::bitplane::last_deferred_stats();
    EXPECT_GT(st.windows, 1);
    EXPECT_GT(st.peak_bytes, 0u);
    EXPECT_LE(st.peak_share, 1.0);
    EXPECT_LE(st.peak_alloc_share, 1.0);
  }
}

/**
 * The deferred buffers' capacities stay within the budget too, on the sequence that would push
 * them past it: a large first window with few pairs (queries of a small radius, so the window's
 * buffers grow to many queries), then queries of a large radius (the `large_k`-th neighbor's)
 * whose many pairs need the pair buffers to grow (the window shrinks to its queries, and a new
 * window releases the old one's).
 */
void capacities_stay_within_the_budget(const window_shape& s, int64_t large_k)
{
  raft::resources res;
  const window_case c(res, s);
  const int64_t few = s.nq * 3 / 4;
  auto radii        = rt::kth_radii(c.dist, s.n, s.nq, DistanceType::L2Expanded, 1);
  const auto large  = rt::kth_radii(c.dist, s.n, s.nq, DistanceType::L2Expanded, large_k);
  std::copy(large.begin() + few, large.end(), radii.begin() + few);
  auto d_radii = test::to_device(res, radii);
  bitplane_index_params ip;
  ip.metric       = DistanceType::L2Expanded;
  ip.n_lists      = s.n_lists;
  ip.bits_per_dim = 4;
  ip.level_bits   = {2, 2};
  auto index      = build(res, ip, raft::make_const_mdspan(c.d_data.view()));
  test::temp_file file("ivf_rabitq_window_capacity");
  test::write_bin_file(file.path, c.data.data(), s.n, s.dim, sizeof(float), 8);
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, s.workspace);
  for (bool exact : {false, true}) {
    SCOPED_TRACE(exact);
    range_search_params sp;
    sp.exact         = exact;
    sp.band_capacity = s.band_capacity;
    auto run         = [&](raft::resources const& r) {
      auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, s.nq, s.n);
      range_search(r,
                   sp,
                   index,
                   raft::make_const_mdspan(c.d_queries.view()),
                   raft::make_const_mdspan(d_radii.view()),
                   std::nullopt,
                   csr);
      return rt::to_host_csr(r, csr);
    };
    index.update_rows(res, raft::make_const_mdspan(c.d_data.view()));
    const auto expected = run(res);
    index.update_rows(res, row_file{file.path, 8, io_mode::direct});
    detail::bitplane::last_deferred_stats() = {};
    rt::expect_identical(run(small), expected);
    const auto st = detail::bitplane::last_deferred_stats();
    // the first windows hold few or no pairs (a window without pairs decides nothing, so the count
    // is of gathers); the budget, not the count, is the point
    EXPECT_GE(st.windows, 1);
    EXPECT_LE(st.peak_share, 1.0);
    EXPECT_GT(st.peak_alloc_share, 0.0);
    EXPECT_LE(st.peak_alloc_share, 1.0) << "the buffers' capacities, not only their contents";
    // the sequence ran the paths that keep the capacities in bounds
    EXPECT_GT(st.releases, 0);
    EXPECT_GT(st.shrinks, 0);
  }
}

/**
 * One batch's window within the budget: with small undecided-pair buffers and a large max_batch,
 * the planner would put many queries in one batch, whose prepared queries alone pass a quarter of
 * the workspace (twice over at both shapes). The planner's batch is bounded by the band buffers (24
 * x band_capacity bytes per query) and a window by the prepared queries (4 x padded_dim + 24 bytes
 * each), both from a quarter of the free workspace, so the cap binds when a prepared query is the
 * larger: 16,408 > 1,536 bytes at the full shape (4,096 dimensions, band_capacity 64), 1,048 > 384
 * at the small one (256, 16). A deferred call's batch is capped at what its window may hold, so the
 * window stays within the budget.
 */
void one_batch_within_the_budget(const window_shape& s)
{
  raft::resources res;
  const window_case c(res, s);
  auto d_radii =
    test::to_device(res, rt::kth_radii(c.dist, s.n, s.nq, DistanceType::L2Expanded, 5));
  bitplane_index_params ip;
  ip.metric       = DistanceType::L2Expanded;
  ip.n_lists      = s.n_lists;
  ip.bits_per_dim = 4;
  ip.level_bits   = {2, 2};
  auto index      = build(res, ip, raft::make_const_mdspan(c.d_data.view()));
  test::temp_file file("ivf_rabitq_window_batch");
  test::write_bin_file(file.path, c.data.data(), s.n, s.dim, sizeof(float), 8);
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, s.workspace);
  range_search_params sp;
  sp.band_capacity = s.band_capacity;
  sp.max_batch     = 4096;
  auto run         = [&](raft::resources const& r) {
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, s.nq, s.n);
    range_search(r,
                 sp,
                 index,
                 raft::make_const_mdspan(c.d_queries.view()),
                 raft::make_const_mdspan(d_radii.view()),
                 std::nullopt,
                 csr);
    return rt::to_host_csr(r, csr);
  };
  index.update_rows(res, raft::make_const_mdspan(c.d_data.view()));
  const auto expected = run(small);
  index.update_rows(res, row_file{file.path, 8, io_mode::direct});
  detail::bitplane::last_deferred_stats() = {};
  rt::expect_identical(run(small), expected);
  const auto st = detail::bitplane::last_deferred_stats();
  EXPECT_GT(st.capped_batches, 0) << "the planner's batch was capped at what a window holds";
  EXPECT_GT(st.windows, 0);
  EXPECT_LE(st.peak_share, 1.0);
  EXPECT_LE(st.peak_alloc_share, 1.0);
}

/** The deferred exact level's window stays within its budget (full shape). */
TEST(IvfRabitqRowFileWindow, ManyQueriesUnderASmallWorkspace)
{
  many_queries_under_a_small_workspace({2000, 16384, 1024, 16, 10, size_t{32} << 20, 0});
}

/** The deferred buffers' capacities stay within the budget (full shape). */
TEST(IvfRabitqRowFileWindow, CapacitiesStayWithinTheBudget)
{
  capacities_stay_within_the_budget({2000, 16384, 1024, 16, 10, size_t{32} << 20, 0}, 500);
}

/** A deferred call's batch is capped at what its window may hold (full shape). */
TEST(IvfRabitqRowFileWindow, OneBatchWithinTheBudget)
{
  one_batch_within_the_budget({1000, 2048, 4096, 8, 8, size_t{64} << 20, 64});
}

/** ManyQueriesUnderASmallWorkspace at the small, racecheck-sized shape. */
TEST(IvfRabitqRowFileWindowSmall, ManyQueriesUnderASmallWorkspace)
{
  many_queries_under_a_small_workspace({1000, 2048, 256, 16, 10, size_t{4} << 20, 256});
}

/** CapacitiesStayWithinTheBudget at the small, racecheck-sized shape. */
TEST(IvfRabitqRowFileWindowSmall, CapacitiesStayWithinTheBudget)
{
  capacities_stay_within_the_budget({1000, 4096, 256, 16, 10, size_t{4} << 20, 1024}, 250);
}

/** OneBatchWithinTheBudget at the small, racecheck-sized shape. */
TEST(IvfRabitqRowFileWindowSmall, OneBatchWithinTheBudget)
{
  one_batch_within_the_budget({500, 2048, 256, 8, 8, size_t{4} << 20, 16});
}

/**
 * The exact level reads the file rows of a batch in chunks bounded by the free workspace: with a
 * small workspace (several chunks per batch) the answer is the same bytes as with a large one.
 */
TEST_F(IvfRabitqRowFileIndexTest, ChunkedRowsUnderASmallWorkspace)
{
  index_->update_rows(res_, row_file{file_.path, 8});
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, size_t{24} << 20);
  for (bool exact : {false, true}) {
    range_search_params sp;
    sp.exact     = exact;
    sp.max_batch = 4;  // the same batches under both workspaces
    auto run     = [&](raft::resources const& r) {
      auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(r, nq_, n_);
      range_search(r,
                   sp,
                   *index_,
                   raft::make_const_mdspan(d_queries_.view()),
                   raft::make_const_mdspan(d_radii_.view()),
                   std::nullopt,
                   csr);
      return rt::to_host_csr(r, csr);
    };
    const auto& reader = index_->row_file_data()->reader;
    const auto g0      = reader.stats().gathers;
    const auto big     = run(res_);
    const auto g1      = reader.stats().gathers;
    const auto got     = run(small);
    const auto g2      = reader.stats().gathers;
    rt::expect_identical(got, big);
    if (exact) { EXPECT_GT(g2 - g1, g1 - g0) << "the small workspace must read in more chunks"; }
  }
}

/**
 * A row larger than the chunk limit: every chunk holds one row (one gather per distinct row), with
 * the same answer. The pinned pool stays within its cap.
 */
TEST_F(IvfRabitqRowFileIndexTest, OneRowPerChunk)
{
  const auto approx = search(res_, false);
  const auto exact  = search(res_, true);
  index_->update_rows(res_, row_file{file_.path, 8});
  const auto file = index_->row_file_data();
  file->set_chunk_bytes_limit(1);
  const auto s0 = file->reader.stats();
  rt::expect_identical(search(res_, false), approx);
  rt::expect_identical(search(res_, true), exact);
  const auto s1 = file->reader.stats();
  EXPECT_GT(s1.records, s0.records);
  EXPECT_EQ(s1.gathers - s0.gathers, s1.records - s0.records) << "one row per chunk";
  EXPECT_GT(file->pooled_bytes(), 0u);
  EXPECT_LE(file->pooled_bytes(), detail::bitplane::row_file_source::kMaxPooledBytes);
}

namespace {

using id_map_type = bitplane_index<float, int64_t>::id_map_type;

/** The dataset id of every position of an index (its id map), on the host. */
auto host_ids(raft::resources const& res, const bitplane_index<float, int64_t>& index)
  -> std::vector<id_map_type>
{
  std::vector<id_map_type> ids(index.size());
  raft::copy(
    ids.data(), index.indices().data_handle(), index.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return ids;
}

/** The rows of `data` [n, dim] in the index's order. */
auto index_ordered(const std::vector<float>& data,
                   const std::vector<id_map_type>& ids,
                   uint32_t dim) -> std::vector<float>
{
  std::vector<float> rows(data.size());
  for (size_t p = 0; p < ids.size(); p++) {
    std::copy_n(data.begin() + int64_t{ids[p]} * dim, dim, rows.begin() + p * dim);
  }
  return rows;
}

auto file_bytes(const std::string& path) -> std::vector<char>
{
  std::ifstream f(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

auto file_exists(const std::string& path) -> bool { return ::access(path.c_str(), F_OK) == 0; }

}  // namespace

/**
 * The build writes the rows in the index's order (`row_file_path`), from device and from host
 * datasets, and `reorder_rows` writes the same file from a dataset-order one (in one range, and in
 * several with a small buffer): a header (rows, dim), then the dataset row at each position.
 */
TEST_F(IvfRabitqRowFileIndexTest, IndexOrderedRowFiles)
{
  int compared = 0;  // the builds whose index was compared with one without the file (see below)
  for (bool on_host : {false, true}) {
    SCOPED_TRACE(on_host);
    test::temp_file ordered("ivf_rabitq_ordered");
    auto ip          = ip_;
    ip.row_file_path = ordered.path;
    auto index =
      on_host
        ? build(res_, ip, raft::make_host_matrix_view<const float, int64_t>(data_.data(), n_, dim_))
        : build(res_, ip, raft::make_const_mdspan(d_data_.view()));
    EXPECT_FALSE(file_exists(ordered.path + ".tmp"));
    const auto h = cuvs::util::read_bin_file_header(ordered.path, sizeof(float));
    EXPECT_EQ(h.n_rows, uint64_t(n_));
    EXPECT_EQ(h.n_cols, uint64_t(dim_));
    EXPECT_EQ(h.data_offset, 8u);
    const auto rows  = index_ordered(data_, host_ids(res_, index), dim_);
    const auto bytes = file_bytes(ordered.path);
    // writing the rows (before the index's arrays are allocated) leaves the index as without it.
    // The balanced k-means accumulates its centers with atomics, so two builds can differ in the
    // last bits of the centers (see test_index.cu): the serialized bytes are compared with the
    // first of up to three builds without the file whose centers agree, and at least one of the
    // two cases must find one (the builds of one placement have come out equal)
    for (int attempt = 0; attempt < 3; attempt++) {
      auto plain =
        on_host
          ? build(
              res_, ip_, raft::make_host_matrix_view<const float, int64_t>(data_.data(), n_, dim_))
          : build(res_, ip_, raft::make_const_mdspan(d_data_.view()));
      if (test::to_host(res_, plain.centers()) == test::to_host(res_, index.centers())) {
        std::ostringstream with_file, without_file;
        serialize(res_, with_file, index);
        serialize(res_, without_file, plain);
        EXPECT_EQ(with_file.str(), without_file.str());
        compared++;
        break;
      }
    }
    ASSERT_EQ(bytes.size(), 8 + rows.size() * sizeof(float));
    EXPECT_EQ(std::memcmp(bytes.data() + 8, rows.data(), rows.size() * sizeof(float)), 0);
    // reorder_rows writes the same bytes, in any number of ranges and any input io_mode, from the
    // index and from its serialized file (which it reads without loading the index)
    test::temp_file serialized("ivf_rabitq_reorder_index");
    serialize(res_, serialized.path, index);
    const uint64_t row_b = dim_ * sizeof(float);
    for (uint64_t buffer : {uint64_t{0}, 700 * row_b, 997 * row_b + row_b / 2}) {
      for (auto mode : {io_mode::buffered, io_mode::direct}) {
        SCOPED_TRACE(buffer);
        test::temp_file reordered("ivf_rabitq_reordered");
        reorder_rows(res_, index, row_file{file_.path, 8, mode}, reordered.path, buffer);
        EXPECT_EQ(file_bytes(reordered.path), bytes);
        EXPECT_FALSE(file_exists(reordered.path + ".tmp"));
        test::temp_file from_file("ivf_rabitq_reordered_from_file");
        reorder_rows(res_, serialized.path, row_file{file_.path, 8, mode}, from_file.path, buffer);
        EXPECT_EQ(file_bytes(from_file.path), bytes);
        EXPECT_FALSE(file_exists(from_file.path + ".tmp"));
      }
    }
  }
  RecordProperty("builds_compared", compared);
  EXPECT_GT(compared, 0) << "no build was compared: every build without row_file_path had other "
                            "k-means centers";
}

/**
 * `reorder_rows`' default buffer: a quarter of the available host memory, at least 256 MiB, at most
 * a quarter of the host's memory and at most the output.
 */
TEST(IvfRabitqRowFileOrder, DefaultReorderBuffer)
{
  using detail::bitplane::default_reorder_buffer_bytes;
  constexpr uint64_t GiB = uint64_t{1} << 30, MiB = uint64_t{1} << 20;
  EXPECT_EQ(default_reorder_buffer_bytes(100 * GiB, 8 * GiB, 64 * GiB), 2 * GiB);
  EXPECT_EQ(default_reorder_buffer_bytes(100 * GiB, 512 * MiB, 64 * GiB), 256 * MiB);
  EXPECT_EQ(default_reorder_buffer_bytes(100 * GiB, 60 * GiB, 64 * GiB), 15 * GiB);
  EXPECT_EQ(default_reorder_buffer_bytes(100 * GiB, 100 * GiB, 64 * GiB), 16 * GiB);
  EXPECT_EQ(default_reorder_buffer_bytes(1 * GiB, 60 * GiB, 64 * GiB), 1 * GiB);
  // on this host: MemAvailable, at most a quarter of the total
  const auto [available, ram] = detail::bitplane::host_memory_bytes();
  EXPECT_GT(available, 0u);
  EXPECT_LE(available, ram);
  const auto d = default_reorder_buffer_bytes(uint64_t{1} << 50);
  EXPECT_GE(d, 256 * MiB);
  EXPECT_LE(d, std::max(ram / 4, 256 * MiB));
}

/**
 * The reader of a serialized index's id map (the file form of `reorder_rows`) walks the layout
 * `serialize` writes without loading the index: round-trip an index and check that it reads the
 * shape, fingerprint and id map that `deserialize` reads, and stops exactly where the level-0 codes
 * begin (so a change of the layout before the levels fails here).
 */
TEST_F(IvfRabitqRowFileIndexTest, SerializedRowOrderFollowsTheLayout)
{
  std::stringstream ss;
  serialize(res_, ss, *index_);
  const auto r = detail::bitplane::read_serialized_row_order(res_, ss);
  EXPECT_EQ(r.n_rows, index_->size());
  EXPECT_EQ(r.dim, index_->dim());
  EXPECT_TRUE(cuvs::util::validate_serialized_dtype<float>(r.dtype, sizeof(r.dtype)));
  EXPECT_EQ(r.ids, host_ids(res_, *index_));
  const auto& want = index_->row_fingerprint();
  ASSERT_EQ(r.fingerprint.size(), want.size());
  for (size_t i = 0; i < want.size(); i++) {
    EXPECT_EQ(r.fingerprint[i].id, want[i].id);
    EXPECT_EQ(r.fingerprint[i].position, want[i].position);
    EXPECT_EQ(r.fingerprint[i].hash, want[i].hash);
  }
  // the reader read the header of the level-0 codes (n rows of level_row_bytes(0) bytes), and the
  // stream is at the codes themselves
  EXPECT_EQ(r.level0_row_bytes, static_cast<uint64_t>(index_->level_row_bytes(0)));
  const size_t level0_bytes = size_t(index_->size()) * index_->level_row_bytes(0);
  std::vector<uint8_t> want0(level0_bytes), got0(level0_bytes);
  raft::copy(
    want0.data(), index_->level_data(0), level0_bytes, raft::resource::get_cuda_stream(res_));
  raft::resource::sync_stream(res_);
  ss.read(reinterpret_cast<char*>(got0.data()), static_cast<std::streamsize>(level0_bytes));
  EXPECT_TRUE(ss.good());
  EXPECT_EQ(got0, want0);
  // a stream of another kind of file: deserialize's messages
  std::stringstream not_index("not an index at all, just some bytes");
  EXPECT_THROW(detail::bitplane::read_serialized_row_order(res_, not_index), raft::logic_error);
}

/** `reorder_rows` takes a dataset-order file of the index's rows, and writes nothing otherwise. */
TEST_F(IvfRabitqRowFileIndexTest, ReorderRowsRejectsWrongFiles)
{
  test::temp_file out("ivf_rabitq_reorder_out");
  auto other = data_;
  other[0] += 1.0f;  // row 0 is always sampled
  test::temp_file changed("ivf_rabitq_changed");
  test::write_bin_file(changed.path, other.data(), n_, dim_, sizeof(float), 8);
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{changed.path, 8}, out.path), raft::logic_error);
  // from the serialized index: the same checks, and the file must be an index
  {
    test::temp_file serialized("ivf_rabitq_reorder_index");
    serialize(res_, serialized.path, *index_);
    EXPECT_THROW(reorder_rows(res_, serialized.path, row_file{changed.path, 8}, out.path),
                 raft::logic_error);
    EXPECT_THROW(reorder_rows(res_, file_.path, row_file{file_.path, 8}, out.path),
                 raft::logic_error);
    EXPECT_THROW(reorder_rows(res_, "/nonexistent/index.bin", row_file{file_.path, 8}, out.path),
                 raft::logic_error);
    // an output that would replace the index file (the file itself, or the file as the staging
    // name of the output) is refused, and the index file is untouched
    const auto index_bytes = file_bytes(serialized.path);
    EXPECT_THROW(reorder_rows(res_, serialized.path, row_file{file_.path, 8}, serialized.path),
                 raft::logic_error);
    test::temp_file over_index("ivf_rabitq_reorder_over_index");
    ASSERT_EQ(::symlink(serialized.path.c_str(), (over_index.path + ".tmp").c_str()), 0);
    EXPECT_THROW(reorder_rows(res_, serialized.path, row_file{file_.path, 8}, over_index.path),
                 raft::logic_error);
    std::remove((over_index.path + ".tmp").c_str());
    EXPECT_EQ(file_bytes(serialized.path), index_bytes);
    EXPECT_FALSE(file_exists(over_index.path));
    // truncated index files: cut in the header, in its arrays, inside the id map (after its first
    // id, and one byte short of its end) and right after it (before and inside the header of the
    // level-0 codes)
    const auto whole     = file_bytes(serialized.path);
    const auto ids       = host_ids(res_, *index_);
    const auto* id_bytes = reinterpret_cast<const char*>(ids.data());
    const auto at =
      std::search(whole.begin(), whole.end(), id_bytes, id_bytes + ids.size() * sizeof(ids[0]));
    ASSERT_NE(at, whole.end());
    const auto ids_at  = static_cast<size_t>(at - whole.begin());
    const auto ids_end = ids_at + ids.size() * sizeof(ids[0]);
    for (size_t keep : {size_t{200},
                        whole.size() / 64,
                        ids_at + sizeof(ids[0]),
                        ids_end - 1,
                        ids_end,
                        ids_end + 16}) {
      test::temp_file truncated("ivf_rabitq_reorder_truncated");
      {
        std::ofstream f(truncated.path, std::ios::binary | std::ios::trunc);
        f.write(whole.data(), static_cast<std::streamsize>(keep));
      }
      EXPECT_THROW(reorder_rows(res_, truncated.path, row_file{file_.path, 8}, out.path),
                   raft::logic_error)
        << keep;
    }
  }
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{file_.path, 4}, out.path), raft::logic_error);
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{file_.path, 6}, out.path), raft::logic_error);
  EXPECT_THROW(
    reorder_rows(
      res_, *index_, row_file{file_.path, 8, io_mode::buffered, row_order::index}, out.path),
    raft::logic_error);
  EXPECT_THROW(
    reorder_rows(res_, *index_, row_file{file_.path, 8, static_cast<io_mode>(3)}, out.path),
    raft::logic_error);
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{file_.path, 8}, "/nonexistent/rows.fbin"),
               raft::logic_error);
  EXPECT_FALSE(file_exists(out.path));
  EXPECT_FALSE(file_exists(out.path + ".tmp"));
  // an id map that is not a permutation (a dataset id at two positions, as a corrupt index file
  // would give) is refused before anything is written
  {
    auto ids = host_ids(res_, *index_);
    ids[1]   = ids[0];
    test::temp_file dup("ivf_rabitq_reorder_duplicate_id");
    EXPECT_THROW(detail::bitplane::write_index_ordered_rows_from_host(
                   res_, ids.data(), n_, dim_, data_.data(), dup.path),
                 raft::logic_error);
    EXPECT_FALSE(file_exists(dup.path));
    EXPECT_FALSE(file_exists(dup.path + ".tmp"));
  }
  // an output that would replace or truncate the input: the input itself, a link to it, or a path
  // whose staging file (path + ".tmp") is the input
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{file_.path, 8}, file_.path), raft::logic_error);
  test::temp_file link("ivf_rabitq_reorder_link");
  ASSERT_EQ(::symlink(file_.path.c_str(), link.path.c_str()), 0);
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{file_.path, 8}, link.path), raft::logic_error);
  test::temp_file staged("ivf_rabitq_reorder_staged");
  test::write_bin_file(staged.path + ".tmp", data_.data(), n_, dim_, sizeof(float), 8);
  EXPECT_THROW(reorder_rows(res_, *index_, row_file{staged.path + ".tmp", 8}, staged.path),
               raft::logic_error);
  index_->update_rows(res_, row_file{staged.path + ".tmp", 8});  // untouched
  std::remove((staged.path + ".tmp").c_str());
  index_->update_rows(res_, row_file{file_.path, 8});
}

/** A host build refuses a `row_file_path` that names the file its dataset is mapped from. */
TEST_F(IvfRabitqRowFileIndexTest, RowFilePathRefusesTheDatasetsFile)
{
  const int fd = ::open(file_.path.c_str(), O_RDONLY | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  const size_t bytes = 8 + size_t(n_) * dim_ * sizeof(float);
  void* map          = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  ASSERT_NE(map, MAP_FAILED);
  const auto* rows = reinterpret_cast<const float*>(static_cast<const uint8_t*>(map) + 8);
  const auto view  = raft::make_host_matrix_view<const float, int64_t>(rows, n_, dim_);
  auto ip          = ip_;
  ip.row_file_path = file_.path;
  EXPECT_THROW((void)build(res_, ip, view), raft::logic_error);
  test::temp_file other("ivf_rabitq_mapped_out");
  ip.row_file_path = other.path;
  auto built       = build(res_, ip, view);
  ::munmap(map, bytes);
  built.update_rows(res_, row_file{other.path, 8, io_mode::buffered, row_order::index});
  index_->update_rows(res_, row_file{file_.path, 8});  // the dataset's file is untouched
}

/**
 * Rows in the index's order give the answers and statuses of rows in dataset order: from a file in
 * every io_mode, and on the device. A file in one order does not pass for the other (the files have
 * the same size, rows and dim: the fingerprint's order witnesses reject it), and a failed attach
 * keeps the rows and the order attached before it.
 */
TEST_F(IvfRabitqRowFileIndexTest, IndexOrderedRowsGiveIdenticalAnswers)
{
  test::temp_file ordered("ivf_rabitq_ordered");
  auto ip          = ip_;
  ip.row_file_path = ordered.path;
  index_.emplace(build(res_, ip, raft::make_const_mdspan(d_data_.view())));
  EXPECT_EQ(index_->rows_order(), row_order::dataset);
  const auto approx = search(res_, false);
  const auto exact  = search(res_, true);
  auto capped       = [&]() {
    range_search_params sp;
    sp.max_k  = 5;
    sp.select = cuvs::neighbors::range_select::best;
    auto csr  = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, nq_, n_);
    range_search(res_,
                 sp,
                 *index_,
                 raft::make_const_mdspan(d_queries_.view()),
                 raft::make_const_mdspan(d_radii_.view()),
                 std::nullopt,
                 csr);
    return rt::to_host_csr(res_, csr);
  };
  const auto best = capped();
  for (auto mode : {io_mode::pinned, io_mode::buffered, io_mode::direct}) {
    SCOPED_TRACE(static_cast<int>(mode));
    index_->update_rows(res_, row_file{ordered.path, 8, mode, row_order::index});
    EXPECT_EQ(index_->rows_order(), row_order::index);
    rt::expect_identical(search(res_, false), approx);
    rt::expect_identical(search(res_, true), exact);
    rt::expect_identical(capped(), best);
  }
  const auto rows   = index_ordered(data_, host_ids(res_, *index_), dim_);
  const auto d_rows = test::to_device(res_, rows, n_, dim_);
  index_->update_rows(res_, raft::make_const_mdspan(d_rows.view()), row_order::index);
  rt::expect_identical(search(res_, true), exact);
  rt::expect_identical(capped(), best);
  // the wrong order (in every io_mode), an invalid order
  EXPECT_EQ(index_->row_fingerprint().size(), 18u) << "16 samples and 2 order witnesses";
  for (auto mode : {io_mode::pinned, io_mode::buffered, io_mode::direct}) {
    EXPECT_THROW(index_->update_rows(res_, row_file{ordered.path, 8, mode}), raft::logic_error);
    EXPECT_THROW(index_->update_rows(res_, row_file{file_.path, 8, mode, row_order::index}),
                 raft::logic_error);
  }
  EXPECT_THROW(
    index_->update_rows(res_, row_file{file_.path, 8, io_mode::pinned, static_cast<row_order>(2)}),
    raft::logic_error);
  EXPECT_THROW(
    index_->update_rows(res_, raft::make_const_mdspan(d_data_.view()), static_cast<row_order>(2)),
    raft::logic_error);
  // views in the wrong order fail at the witnesses too, on the device and in pinned host memory
  EXPECT_THROW(index_->update_rows(res_, raft::make_const_mdspan(d_rows.view())),
               raft::logic_error);
  EXPECT_THROW(index_->update_rows(res_, raft::make_const_mdspan(d_data_.view()), row_order::index),
               raft::logic_error);
  auto pinned = raft::make_pinned_matrix<float, int64_t>(res_, n_, dim_);
  std::copy(rows.begin(), rows.end(), pinned.data_handle());
  const auto pinned_rows =
    raft::make_host_matrix_view<const float, int64_t>(pinned.data_handle(), n_, dim_);
  EXPECT_THROW(index_->update_rows(res_, pinned_rows), raft::logic_error);
  EXPECT_EQ(index_->rows_order(), row_order::index);
  index_->update_rows(res_, pinned_rows, row_order::index);
  rt::expect_identical(search(res_, true), exact);
  index_->update_rows(res_, raft::make_const_mdspan(d_data_.view()));
  EXPECT_EQ(index_->rows_order(), row_order::dataset);
  rt::expect_identical(search(res_, true), exact);
}

/**
 * With rows smaller than a page, the rows a query takes from a list share pages in an
 * index-ordered file: an exact search of one query reads the same rows in fewer extents and bytes.
 */
TEST_F(IvfRabitqRowFileIndexTest, IndexOrderReadsFewerPages)
{
  test::temp_file ordered("ivf_rabitq_ordered");
  auto ip          = ip_;
  ip.row_file_path = ordered.path;
  index_.emplace(build(res_, ip, raft::make_const_mdspan(d_data_.view())));
  auto reads = [&](const row_file& f) {
    index_->update_rows(res_, f);
    const auto s0 = index_->row_file_data()->reader.stats();
    range_search_params sp;
    sp.exact = true;
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res_, 1, n_);
    range_search(
      res_,
      sp,
      *index_,
      raft::make_device_matrix_view<const float, int64_t>(d_queries_.data_handle(), 1, dim_),
      raft::make_device_vector_view<const float, int64_t>(d_radii_.data_handle(), 1),
      std::nullopt,
      csr);
    raft::resource::sync_stream(res_);
    const auto s1 = index_->row_file_data()->reader.stats();
    return std::vector<uint64_t>{
      s1.records - s0.records, s1.extents - s0.extents, s1.bytes - s0.bytes};
  };
  const auto by_id  = reads(row_file{file_.path, 8, io_mode::direct});
  const auto by_pos = reads(row_file{ordered.path, 8, io_mode::direct, row_order::index});
  EXPECT_EQ(by_pos[0], by_id[0]) << "the same rows";
  EXPECT_LT(by_pos[1], by_id[1]);
  EXPECT_LT(by_pos[2], by_id[2]);
}

/**
 * `row_positions`: the position of each dataset id (duplicates too), -1 for ids not in the index;
 * all ids give the inverse of the id map.
 */
TEST_F(IvfRabitqRowFileIndexTest, RowPositions)
{
  const auto ids = host_ids(res_, *index_);
  auto positions = [&](const std::vector<int64_t>& want) {
    auto d_want = test::to_device(res_, want);
    auto d_pos  = raft::make_device_vector<int64_t, int64_t>(res_, int64_t(want.size()));
    row_positions(res_, *index_, raft::make_const_mdspan(d_want.view()), d_pos.view());
    std::vector<int64_t> pos(want.size());
    raft::copy(pos.data(), d_pos.data_handle(), want.size(), raft::resource::get_cuda_stream(res_));
    raft::resource::sync_stream(res_);
    return pos;
  };
  const std::vector<int64_t> some{4321, 0, n_ - 1, 17, 17, n_, -5, 2};
  const auto pos = positions(some);
  for (size_t i = 0; i < some.size(); i++) {
    if (some[i] >= 0 && some[i] < n_) {
      ASSERT_GE(pos[i], 0) << i;
      EXPECT_EQ(ids[pos[i]], some[i]) << i;
    } else {
      EXPECT_EQ(pos[i], -1) << i;
    }
  }
  std::vector<int64_t> all(n_);
  std::iota(all.begin(), all.end(), 0);
  std::shuffle(all.begin(), all.end(), std::mt19937_64(3));
  const auto pa = positions(all);
  for (int64_t i = 0; i < n_; i++) {
    ASSERT_EQ(ids[pa[i]], all[i]) << i;
  }
  EXPECT_TRUE(positions({}).empty());
  auto d_two = raft::make_device_vector<int64_t, int64_t>(res_, 2);
  auto d_one = raft::make_device_vector<int64_t, int64_t>(res_, 1);
  EXPECT_THROW(row_positions(res_, *index_, raft::make_const_mdspan(d_two.view()), d_one.view()),
               raft::logic_error);
}

namespace {

/** Rows that are copies of one value, but row `k`, which is another. */
auto one_odd_row(int64_t n, uint32_t dim, int64_t k) -> std::vector<float>
{
  std::vector<float> data(n * dim);
  for (int64_t i = 0; i < n; i++) {
    for (uint32_t j = 0; j < dim; j++) {
      data[i * dim + j] = i != k ? 1.0f + 0.01f * j : -1.0f - 0.02f * j;
    }
  }
  return data;
}

auto build_two_value_index(raft::resources const& res,
                           const std::vector<float>& data,
                           int64_t n,
                           uint32_t dim,
                           uint32_t n_lists,
                           const std::string& row_file_path) -> bitplane_index<float, int64_t>
{
  auto d = test::to_device(res, data, n, dim);
  bitplane_index_params ip;
  ip.metric        = DistanceType::L2Expanded;
  ip.n_lists       = n_lists;
  ip.bits_per_dim  = 2;
  ip.row_file_path = row_file_path;
  return build(res, ip, raft::make_const_mdspan(d.view()));
}

}  // namespace

/**
 * Duplicated rows that the 16 evenly spaced samples cannot tell apart: copies of one value but one
 * row (at an id that is not sampled, nor are its neighbours), in two lists. The two orders differ
 * at two records only, the odd row's id and its position; no sample's position is the odd row's
 * id, so the samples alone would take a dataset-order file attached as index-ordered. The order
 * witnesses are those two records, so a file in the wrong order is rejected both ways.
 */
TEST(IvfRabitqRowFileOrder, WitnessesRejectTheWrongOrderOfDuplicatedRows)
{
  raft::resources res;
  const int64_t n    = 4000;
  const uint32_t dim = 32;
  const auto data    = one_odd_row(n, dim, 1234);  // samples: ids 0, 266, ..., 1066, 1333, ...
  test::temp_file by_id("ivf_rabitq_two_values"), by_pos("ivf_rabitq_two_values_ordered");
  test::write_bin_file(by_id.path, data.data(), n, dim, sizeof(float), 8);
  auto index    = build_two_value_index(res, data, n, dim, 2, by_pos.path);
  const auto ds = file_bytes(by_id.path);
  const auto ix = file_bytes(by_pos.path);
  ASSERT_NE(ds, ix) << "the index's order must move the odd row";
  const auto& fp = index.row_fingerprint();
  ASSERT_EQ(fp.size(), 18u);
  // which samples tell the orders apart (the hash of the record a file in the wrong order has)
  const uint64_t row_b = dim * sizeof(float);
  auto hash_at         = [&](const std::vector<char>& f, int64_t record) {
    return detail::bitplane::hash_row(f.data() + 8 + record * row_b, row_b);
  };
  // the samples a dataset-order file attached as index-ordered fails (record = position)
  int tell_index = 0;
  for (size_t i = 0; i < 16; i++) {
    tell_index += hash_at(ds, fp[i].position) != fp[i].hash;
  }
  EXPECT_EQ(tell_index, 0) << "the samples alone would take a dataset-order file as index-ordered";
  EXPECT_NE(hash_at(ds, fp[16].position), fp[16].hash) << "witness of the index's order";
  EXPECT_NE(hash_at(ix, fp[17].id), fp[17].hash) << "witness of dataset order";
  for (auto mode : {io_mode::pinned, io_mode::buffered, io_mode::direct}) {
    SCOPED_TRACE(static_cast<int>(mode));
    index.update_rows(res, row_file{by_id.path, 8, mode});
    index.update_rows(res, row_file{by_pos.path, 8, mode, row_order::index});
    EXPECT_THROW(index.update_rows(res, row_file{by_id.path, 8, mode, row_order::index}),
                 raft::logic_error);
    EXPECT_THROW(index.update_rows(res, row_file{by_pos.path, 8, mode}), raft::logic_error);
  }
  test::temp_file out("ivf_rabitq_two_values_reordered");
  EXPECT_THROW(reorder_rows(res, index, row_file{by_pos.path, 8}, out.path), raft::logic_error);
  reorder_rows(res, index, row_file{by_id.path, 8}, out.path);
  EXPECT_EQ(file_bytes(out.path), ix);
}

/**
 * An index whose order moves no row (one list: positions in dataset order) writes the same file in
 * both orders, records no order witnesses, and takes the file in either order.
 */
TEST(IvfRabitqRowFileOrder, OneListKeepsTheDatasetOrder)
{
  raft::resources res;
  const int64_t n    = 3000;
  const uint32_t dim = 32;
  const auto data    = one_odd_row(n, dim, 1234);
  test::temp_file by_id("ivf_rabitq_one_list"), by_pos("ivf_rabitq_one_list_ordered");
  test::write_bin_file(by_id.path, data.data(), n, dim, sizeof(float), 8);
  auto index     = build_two_value_index(res, data, n, dim, 1, by_pos.path);
  const auto ids = host_ids(res, index);
  std::vector<id_map_type> iota(n);
  std::iota(iota.begin(), iota.end(), 0);
  ASSERT_EQ(ids, iota);
  EXPECT_EQ(file_bytes(by_id.path), file_bytes(by_pos.path));
  EXPECT_EQ(index.row_fingerprint().size(), 16u);
  for (auto order : {row_order::dataset, row_order::index}) {
    for (const auto* path : {&by_id.path, &by_pos.path}) {
      index.update_rows(res, row_file{*path, 8, io_mode::direct, order});
      EXPECT_EQ(index.rows_order(), order);
    }
  }
}

/**
 * Half rows with the cosine metric (the exact level normalizes the rows on the fly) and a host id
 * map: file rows in one chunk and one row per chunk give the answer of device rows.
 */
TEST(IvfRabitqRowFileHalf, CosineHalfRowsMatchDeviceRows)
{
  raft::resources res;
  const int64_t n = 4000, nq = 24;
  const uint32_t dim = 64;
  auto data          = test::clustered_data(n, dim, 8, 11);
  std::vector<half> rows(data.size());
  for (size_t i = 0; i < data.size(); i++) {
    rows[i] = __float2half(data[i]);
    data[i] = __half2float(rows[i]);  // the reference is computed on the rounded rows
  }
  std::vector<float> queries(data.begin(), data.begin() + nq * dim);
  for (auto& v : queries) {
    v += 0.01f;
  }
  auto d_rows     = test::to_device(res, rows, n, dim);
  auto d_data     = test::to_device(res, data, n, dim);
  auto d_queries  = test::to_device(res, queries, nq, dim);
  const auto dist = rt::brute_force_distances<float>(
    res, d_data.data_handle(), n, d_queries.data_handle(), nq, dim, DistanceType::CosineExpanded);
  auto radii   = rt::kth_radii(dist, n, nq, DistanceType::CosineExpanded, 60);
  auto d_radii = test::to_device(res, radii);
  bitplane_index_params ip;
  ip.metric        = DistanceType::CosineExpanded;
  ip.n_lists       = 16;
  ip.bits_per_dim  = 6;
  ip.device_levels = 1;
  ip.id_map        = memory_placement::host;
  auto index       = build(res, ip, raft::make_const_mdspan(d_rows.view()));
  auto search      = [&](bool exact) {
    range_search_params sp;
    sp.exact = exact;
    auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, n);
    range_search(res,
                 sp,
                 index,
                 raft::make_const_mdspan(d_queries.view()),
                 raft::make_const_mdspan(d_radii.view()),
                 std::nullopt,
                 csr);
    return rt::to_host_csr(res, csr);
  };
  const auto approx = search(false);
  const auto exact  = search(true);
  EXPECT_GT(exact.offsets.back(), 0);
  test::temp_file file("ivf_rabitq_row_file_half");
  test::write_bin_file(file.path, rows.data(), n, dim, sizeof(half), 8);
  index.update_rows(res, row_file{file.path, 8});
  rt::expect_identical(search(false), approx);
  rt::expect_identical(search(true), exact);
  index.row_file_data()->set_chunk_bytes_limit(1);
  rt::expect_identical(search(false), approx);
  rt::expect_identical(search(true), exact);
}

/** Two host threads, each with its own resources, search one index with file rows at once. */
TEST_F(IvfRabitqRowFileIndexTest, TwoThreads)
{
  const auto exact = search(res_, true);
  index_->update_rows(res_, row_file{file_.path, 8});
  rt::expect_identical(search(res_, true), exact);  // one thread
  std::vector<rt::host_csr> got(2 * 4);
  auto worker = [&](int t) {
    raft::resources res;
    for (int i = 0; i < 4; i++) {
      got[t * 4 + i] = search(res, true);
    }
  };
  std::thread a(worker, 0), b(worker, 1);
  a.join();
  b.join();
  for (const auto& g : got) {
    rt::expect_identical(g, exact);
  }
  // buffered reads (the default): the reader's descriptor and one per team thread, which two
  // threads that search at once share; they close with the index
  const auto open = test::descriptor_flags(file_.path).size();
  EXPECT_GE(open, 2u);
  EXPECT_LE(open, size_t{1} + file_record_reader::default_io_threads());
  index_.reset();
  EXPECT_TRUE(test::descriptor_flags(file_.path).empty());
}

namespace {

/** Answers, statuses and counts of a search (see IoModesGiveIdenticalAnswersAndStatuses). */
struct level_answer {
  rt::host_csr csr;
  std::vector<cuvs::neighbors::range_status> status;
  std::vector<int64_t> totals;
};

auto search_levels(raft::resources const& res,
                   const bitplane_index<float, int64_t>& index,
                   const raft::device_matrix<float, int64_t>& queries,
                   const raft::device_vector<float, int64_t>& radii,
                   bool exact,
                   int64_t max_k,
                   cuvs::neighbors::range_select select) -> level_answer
{
  const int64_t nq = queries.extent(0);
  range_search_params sp;
  sp.exact           = exact;
  sp.max_k           = max_k;
  sp.select          = select;
  sp.exact_totals    = max_k > 0;
  auto status        = raft::make_device_vector<cuvs::neighbors::range_status, int64_t>(res, nq);
  auto totals        = raft::make_device_vector<int64_t, int64_t>(res, nq);
  sp.query_status    = status.view();
  sp.total_neighbors = totals.view();
  auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(res, nq, index.size());
  range_search(res,
               sp,
               index,
               raft::make_const_mdspan(queries.view()),
               raft::make_const_mdspan(radii.view()),
               std::nullopt,
               csr);
  level_answer a{rt::to_host_csr(res, csr),
                 std::vector<cuvs::neighbors::range_status>(nq),
                 std::vector<int64_t>(nq)};
  raft::copy(a.status.data(), status.data_handle(), nq, raft::resource::get_cuda_stream(res));
  raft::copy(a.totals.data(), totals.data_handle(), nq, raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return a;
}

auto serialized(raft::resources const& res, const bitplane_index<float, int64_t>& index)
  -> std::string
{
  std::stringstream ss;
  serialize(res, ss, index);
  return ss.str();
}

void expect_same_answers(const std::vector<level_answer>& got,
                         const std::vector<level_answer>& want)
{
  ASSERT_EQ(got.size(), want.size());
  for (size_t c = 0; c < got.size(); c++) {
    SCOPED_TRACE(c);
    if (c < 3) {
      rt::expect_identical(got[c].csr, want[c].csr);
    } else {
      EXPECT_EQ(got[c].csr.offsets, want[c].csr.offsets);  // any max_k pairs: the counts
    }
    EXPECT_EQ(got[c].status, want[c].status);
    EXPECT_EQ(got[c].totals, want[c].totals);
  }
}

/** How a level file is attached: the io_mode of the levels on the file, and the host_levels. */
struct attach_case {
  io_mode mode;
  uint32_t host;
};

auto describe(const attach_case& a) -> std::string
{
  return "io_mode " + std::to_string(static_cast<int>(a.mode)) + ", host_levels " +
         std::to_string(a.host);
}

}  // namespace

/**
 * An index with two refine levels in pinned host memory (level 0 on the device, a host id map) and
 * its level file, searched in four cases (run_cases: approximate and exact uncapped, best-k, a cap
 * with exact counts).
 */
class IvfRabitqLevelFileTest : public ::testing::Test {
 protected:
  void SetUp() override
  {
    data_    = test::clustered_data(n_, dim_, 10, 5);
    queries_ = std::vector<float>(data_.begin(), data_.begin() + nq_ * dim_);
    for (auto& v : queries_) {
      v += 0.01f;
    }
    d_data_    = test::to_device(res_, data_, n_, dim_);
    d_queries_ = test::to_device(res_, queries_, nq_, dim_);
    auto dist  = rt::brute_force_distances<float>(res_,
                                                 d_data_.data_handle(),
                                                 n_,
                                                 d_queries_.data_handle(),
                                                 nq_,
                                                 dim_,
                                                 DistanceType::L2Expanded);
    d_radii_   = test::to_device(res_, rt::kth_radii(dist, n_, nq_, DistanceType::L2Expanded, 100));
    ip_.metric = DistanceType::L2Expanded;
    ip_.n_lists       = 32;
    ip_.bits_per_dim  = 6;
    ip_.level_bits    = {2, 2, 2};
    ip_.device_levels = 1;
    ip_.id_map        = memory_placement::host;
    index_.emplace(build(res_, ip_, raft::make_const_mdspan(d_data_.view())));
  }

  auto run_cases(const bitplane_index<float, int64_t>& index) -> std::vector<level_answer>
  {
    using cuvs::neighbors::range_select;
    std::vector<level_answer> out;
    out.push_back(search_levels(res_, index, d_queries_, d_radii_, false, 0, range_select::any));
    out.push_back(search_levels(res_, index, d_queries_, d_radii_, true, 0, range_select::any));
    out.push_back(search_levels(res_, index, d_queries_, d_radii_, false, 5, range_select::best));
    out.push_back(search_levels(res_, index, d_queries_, d_radii_, false, 1, range_select::any));
    return out;
  }

  static void expect_same(const std::vector<level_answer>& got,
                          const std::vector<level_answer>& want)
  {
    expect_same_answers(got, want);
  }

  /** This test's level file with `host` of the index's two refine levels in pinned memory. */
  [[nodiscard]] auto attach(uint32_t host, io_mode mode = io_mode::buffered) const -> level_file
  {
    return level_file{file_.path, mode, 0, host};
  }

  raft::resources res_;
  int64_t n_ = 6000, nq_ = 40;
  uint32_t dim_ = 96;
  std::vector<float> data_, queries_;
  raft::device_matrix<float, int64_t> d_data_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_matrix<float, int64_t> d_queries_ =
    raft::make_device_matrix<float, int64_t>(res_, 0, 0);
  raft::device_vector<float, int64_t> d_radii_ = raft::make_device_vector<float, int64_t>(res_, 0);
  bitplane_index_params ip_;
  std::optional<bitplane_index<float, int64_t>> index_;
  test::temp_file file_{"ivf_rabitq_levels"};
};

/**
 * Refine levels on a level file: every placement (both refine levels on the file, read buffered or
 * direct; level 1 in pinned host memory and level 2 on the file; both pinned, read back from the
 * file), and refine levels in device memory, give the same answers, statuses and counts. The levels
 * on the file are read from it, the others not; pinned levels read back byte for byte (the
 * serialized index is the same).
 */
TEST_F(IvfRabitqLevelFileTest, ModesGiveIdenticalAnswersAndStatuses)
{
  const auto expected = run_cases(*index_);
  const auto bytes    = serialized(res_, *index_);
  write_level_file(res_, *index_, file_.path);
  // every level in device memory
  {
    std::stringstream ss(bytes);
    bitplane_index<float, int64_t> dev(res_);
    deserialize(res_, ss, &dev, 3);
    dev.update_rows(res_, raft::make_const_mdspan(d_data_.view()));
    expect_same(run_cases(dev), expected);
  }
  for (const auto& a : {attach_case{io_mode::buffered, 0},
                        attach_case{io_mode::direct, 0},
                        attach_case{io_mode::buffered, 1},
                        attach_case{io_mode::direct, 1},
                        attach_case{io_mode::buffered, 2}}) {
    SCOPED_TRACE(describe(a));
    index_->update_levels(res_, attach(a.host, a.mode));
    const bool on_file = a.host < 2;
    EXPECT_EQ(index_->host_levels(), a.host);
    EXPECT_EQ(index_->level_file_data() != nullptr, on_file);
    EXPECT_EQ(index_->level_data(1) == nullptr, a.host < 1);
    EXPECT_EQ(index_->level_data(2) == nullptr, a.host < 2);
    expect_same(run_cases(*index_), expected);
    if (on_file) {
      const auto& src = *index_->level_file_data();
      EXPECT_EQ(src.first_level, 1 + a.host);
      // a search reads the levels on the file from it, and the pinned levels not
      for (uint32_t k = 1; k < 3; k++) {
        if (k < 1 + a.host) {
          EXPECT_EQ(src.records_read[k].load(), 0u) << "level " << k;
        } else {
          EXPECT_GT(src.records_read[k].load(), 0u) << "level " << k;
        }
      }
      EXPECT_THROW(serialized(res_, *index_), raft::logic_error);
    }
  }
  EXPECT_EQ(serialized(res_, *index_), bytes) << "pinned levels read back byte for byte";
  // level 1 in device memory, level 2 on the file
  {
    std::stringstream ss(bytes);
    bitplane_index<float, int64_t> two(res_);
    deserialize(res_, ss, &two, 2);
    two.update_levels(res_, level_file{file_.path, io_mode::direct});
    EXPECT_EQ(two.host_levels(), 0u);
    EXPECT_NE(two.level_data(1), nullptr);
    EXPECT_EQ(two.level_data(2), nullptr);
    two.update_rows(res_, raft::make_const_mdspan(d_data_.view()));
    expect_same(run_cases(two), expected);
  }
}

/**
 * A serialize refused because the refine levels are read from a level file writes nothing: an
 * existing file stays byte for byte, and a stream stays empty.
 */
TEST_F(IvfRabitqLevelFileTest, RefusedSerializeWritesNothing)
{
  write_level_file(res_, *index_, file_.path);
  test::temp_file saved("ivf_rabitq_saved_index");
  serialize(res_, saved.path, *index_);
  std::ifstream in(saved.path, std::ios::binary);
  const std::vector<char> before{std::istreambuf_iterator<char>(in),
                                 std::istreambuf_iterator<char>()};
  ASSERT_GT(before.size(), 0u);
  index_->update_levels(res_, level_file{file_.path, io_mode::buffered});
  EXPECT_THROW(serialize(res_, saved.path, *index_), raft::logic_error);
  std::ifstream again(saved.path, std::ios::binary);
  const std::vector<char> after{std::istreambuf_iterator<char>(again),
                                std::istreambuf_iterator<char>()};
  EXPECT_EQ(after, before) << "the existing file is left as it is";
  std::stringstream ss;
  EXPECT_THROW(serialize(res_, ss, *index_), raft::logic_error);
  EXPECT_TRUE(ss.str().empty());
  // one refine level on the file is refused too
  index_->update_levels(res_, attach(1));
  std::stringstream split;
  EXPECT_THROW(serialize(res_, split, *index_), raft::logic_error);
  EXPECT_TRUE(split.str().empty());
  // pinned levels serialize again
  index_->update_levels(res_, attach(2));
  std::stringstream ok;
  serialize(res_, ok, *index_);
  EXPECT_EQ(ok.str().size(), before.size());
}

/**
 * `deserialize` from a file with a level file allocates no pinned memory for the levels the file
 * serves, and the index gives the answers of pinned levels. The file is read through kvikio, whose
 * device writes compute-sanitizer's initcheck does not track, so the sanitizer runs leave this test
 * out (the stream forms are DeserializeWithALevelFileAllocatesNoLevels).
 */
TEST_F(IvfRabitqLevelFileTest, DeserializeAFileWithALevelFile)
{
  const auto expected = run_cases(*index_);
  write_level_file(res_, *index_, file_.path);
  test::temp_file saved("ivf_rabitq_saved_index");
  serialize(res_, saved.path, *index_);
  const auto level1 = static_cast<uint64_t>(index_->level_bytes(1));
  const auto level2 = static_cast<uint64_t>(index_->level_bytes(2));
  for (const auto& a : {attach_case{io_mode::buffered, 0},
                        attach_case{io_mode::direct, 0},
                        attach_case{io_mode::buffered, 1},
                        attach_case{io_mode::buffered, 2}}) {
    SCOPED_TRACE(describe(a));
    bitplane_index<float, int64_t> loaded(res_);
    deserialize(res_, saved.path, &loaded, 1, memory_placement::device, attach(a.host, a.mode));
    EXPECT_EQ(loaded.host_levels(), a.host);
    const uint64_t pinned = a.host == 0 ? 0 : a.host == 1 ? level1 : level1 + level2;
    if (pinned > 0) {
      EXPECT_GE(loaded.pinned_bytes(), pinned);
      EXPECT_LE(loaded.pinned_bytes(), pinned + 4096);
    } else {
      EXPECT_EQ(loaded.pinned_bytes(), 0u) << "no pinned memory for the levels on the file";
    }
    loaded.update_rows(res_, raft::make_const_mdspan(d_data_.view()));
    expect_same(run_cases(loaded), expected);
  }
}

/**
 * An index whose refine levels are not in memory is not serialized either, and nothing is written:
 * one constructed without host levels, and one whose attach failed while reading its host levels
 * (a test hook fails the read after its first half; the attach then drops the levels, both or
 * level 1 of them). An existing file stays byte for byte, a stream stays empty, a search fails,
 * and a later attach recovers.
 */
TEST_F(IvfRabitqLevelFileTest, SerializeRefusesMissingLevels)
{
  write_level_file(res_, *index_, file_.path);
  test::temp_file saved("ivf_rabitq_saved_index");
  serialize(res_, saved.path, *index_);
  auto bytes_of = [](const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  };
  const auto before = bytes_of(saved.path);
  ASSERT_GT(before.size(), 0u);
  auto expect_refused = [&](const bitplane_index<float, int64_t>& ix) {
    EXPECT_THROW(serialize(res_, saved.path, ix), raft::logic_error);
    EXPECT_EQ(bytes_of(saved.path), before) << "the existing file is left as it is";
    std::stringstream ss;
    EXPECT_THROW(serialize(res_, ss, ix), raft::logic_error);
    EXPECT_TRUE(ss.str().empty());
  };
  {
    SCOPED_TRACE("host_levels = false");
    bitplane_index<float, int64_t> bare(res_,
                                        DistanceType::L2Expanded,
                                        n_,
                                        dim_,
                                        32,
                                        {2, 2, 2},
                                        rotation_kind::fht_kac,
                                        factor_dtype::float32,
                                        1,
                                        memory_placement::device,
                                        record_layout::aligned,
                                        false);
    expect_refused(bare);
  }
  for (uint32_t host : {2u, 1u}) {
    SCOPED_TRACE("a failed attach of host_levels " + std::to_string(host));
    detail::bitplane::level_read_test_failures() = 1;
    EXPECT_THROW(index_->update_levels(res_, attach(host)), raft::logic_error);
    EXPECT_EQ(detail::bitplane::level_read_test_failures().load(), 0);
    EXPECT_EQ(index_->host_levels(), 0u);
    EXPECT_TRUE(index_->level_data(1) == nullptr);
    EXPECT_TRUE(index_->level_data(2) == nullptr);
    EXPECT_TRUE(index_->level_file_data() == nullptr);
    expect_refused(*index_);
    EXPECT_THROW(
      search_levels(
        res_, *index_, d_queries_, d_radii_, false, 0, cuvs::neighbors::range_select::any),
      raft::logic_error);
  }
  index_->update_levels(res_, attach(2));
  std::stringstream ok;
  serialize(res_, ok, *index_);
  EXPECT_EQ(ok.str(), std::string(before.begin(), before.end())) << "the levels read back";
}

/**
 * A level file of another index, a truncated or damaged one, or another file is rejected, and a
 * failed attach keeps the levels the index had.
 */
TEST_F(IvfRabitqLevelFileTest, RejectsWrongFiles)
{
  const auto expected = run_cases(*index_);
  write_level_file(res_, *index_, file_.path);
  std::ifstream in(file_.path, std::ios::binary);
  const std::vector<char> good{std::istreambuf_iterator<char>(in),
                               std::istreambuf_iterator<char>()};
  auto write = [](const std::string& path, const std::vector<char>& b) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(b.data(), b.size());
  };
  // both levels pinned, level 1 pinned (its damaged record must be found though it is not read from
  // the file while searching), both on the file
  for (const auto& a : {attach_case{io_mode::buffered, 2},
                        attach_case{io_mode::buffered, 1},
                        attach_case{io_mode::direct, 0}}) {
    SCOPED_TRACE(describe(a));
    auto lf = [&](const std::string& path) { return level_file{path, a.mode, 0, a.host}; };
    // another index of the same shape
    {
      auto other = test::clustered_data(n_, dim_, 10, 9);
      auto d     = test::to_device(res_, other, n_, dim_);
      auto oi    = build(res_, ip_, raft::make_const_mdspan(d.view()));
      test::temp_file f("ivf_rabitq_levels_other");
      write_level_file(res_, oi, f.path);
      EXPECT_THROW(index_->update_levels(res_, lf(f.path)), raft::logic_error);
    }
    // truncated; a damaged record (the sampled position 0 of level 1); not a level file
    {
      test::temp_file f("ivf_rabitq_levels_bad");
      write(f.path, std::vector<char>(good.begin(), good.end() - 4096));
      EXPECT_THROW(index_->update_levels(res_, lf(f.path)), raft::logic_error);
      auto damaged = good;
      damaged[4096] ^= 1;
      write(f.path, damaged);
      EXPECT_THROW(index_->update_levels(res_, lf(f.path)), raft::logic_error);
      std::vector<float> rows(data_);
      test::write_bin_file(f.path, rows.data(), n_, dim_, sizeof(float), 8);
      EXPECT_THROW(index_->update_levels(res_, lf(f.path)), raft::logic_error);
    }
  }
  // an io_mode a level file is not read with (pinned levels are given by host_levels), more
  // host_levels than refine levels, a missing file
  for (auto mode : {io_mode::pinned, static_cast<io_mode>(3)}) {
    EXPECT_THROW(index_->update_levels(res_, level_file{file_.path, mode}), raft::logic_error);
  }
  EXPECT_THROW(index_->update_levels(res_, attach(3)), raft::logic_error);
  EXPECT_THROW(index_->update_levels(res_, level_file{"/nonexistent/levels.bin"}),
               raft::logic_error);
  EXPECT_NE(index_->level_data(1), nullptr) << "a failed attach keeps the pinned levels";
  EXPECT_EQ(index_->host_levels(), 2u);
  expect_same(run_cases(*index_), expected);
  // every level in device memory: nothing to attach; the levels on file: nothing to write
  {
    std::stringstream ss(serialized(res_, *index_));
    bitplane_index<float, int64_t> dev(res_);
    deserialize(res_, ss, &dev, 3);
    EXPECT_THROW(dev.update_levels(res_, level_file{file_.path}), raft::logic_error);
  }
  index_->update_levels(res_, level_file{file_.path, io_mode::buffered});
  test::temp_file again("ivf_rabitq_levels_again");
  EXPECT_THROW(write_level_file(res_, *index_, again.path), raft::logic_error);
}

/**
 * Level files of records that do not divide a 4 KiB block (blocked records, per_block > 0: 48-byte
 * packed records at 96 dimensions, 320- and 304-byte records at 1,152 padded dimensions, where a
 * pair takes 32 lanes): every io_mode gives the answers of the levels in memory.
 */
TEST(IvfRabitqLevelFileLayouts, BlockedRecordsAndLargeDimensions)
{
  raft::resources res;
  const int64_t n = 3000, nq = 16;
  for (auto [dim, layout] : {std::pair<uint32_t, record_layout>{96, record_layout::packed},
                             {1100, record_layout::aligned},
                             {1100, record_layout::packed}}) {
    SCOPED_TRACE(dim);
    SCOPED_TRACE(static_cast<int>(layout));
    const auto data = test::clustered_data(n, dim, 10, 5);
    std::vector<float> queries(data.begin(), data.begin() + nq * dim);
    for (auto& v : queries) {
      v += 0.01f;
    }
    auto d_data     = test::to_device(res, data, n, dim);
    auto d_queries  = test::to_device(res, queries, nq, dim);
    const auto dist = rt::brute_force_distances<float>(
      res, d_data.data_handle(), n, d_queries.data_handle(), nq, dim, DistanceType::L2Expanded);
    auto d_radii = test::to_device(res, rt::kth_radii(dist, n, nq, DistanceType::L2Expanded, 50));
    bitplane_index_params ip;
    ip.metric         = DistanceType::L2Expanded;
    ip.n_lists        = 16;
    ip.bits_per_dim   = 6;
    ip.level_bits     = {2, 2, 2};
    ip.device_levels  = 1;
    ip.refine_records = layout;
    auto index        = build(res, ip, raft::make_const_mdspan(d_data.view()));
    ASSERT_NE(detail::bitplane::records_per_block(index.level_record_bytes(1)), 0u)
      << "the records must not divide a block";
    auto cases = [&]() {
      using cuvs::neighbors::range_select;
      std::vector<level_answer> out;
      out.push_back(search_levels(res, index, d_queries, d_radii, false, 0, range_select::any));
      out.push_back(search_levels(res, index, d_queries, d_radii, true, 0, range_select::any));
      out.push_back(search_levels(res, index, d_queries, d_radii, false, 5, range_select::best));
      out.push_back(search_levels(res, index, d_queries, d_radii, false, 1, range_select::any));
      return out;
    };
    const auto expected = cases();
    test::temp_file file("ivf_rabitq_levels_layout");
    write_level_file(res, index, file.path);
    for (const auto& a : {attach_case{io_mode::buffered, 0},
                          attach_case{io_mode::direct, 0},
                          attach_case{io_mode::buffered, 1},
                          attach_case{io_mode::buffered, 2}}) {
      SCOPED_TRACE(describe(a));
      index.update_levels(res, level_file{file.path, a.mode, 0, a.host});
      expect_same_answers(cases(), expected);
    }
  }
}

/**
 * A refine level whose gather would take more than a quarter of a small workspace (many queries
 * with many pairs each) runs on ranges of queries, each gathered on its own: the answers are those
 * of the pinned levels in the same workspace.
 */
TEST_F(IvfRabitqLevelFileTest, GatherUnderASmallWorkspace)
{
  write_level_file(res_, *index_, file_.path);
  const int64_t nq = 256;
  std::vector<float> queries(nq * dim_);
  for (int64_t i = 0; i < nq; i++) {
    for (uint32_t j = 0; j < dim_; j++) {
      queries[i * dim_ + j] = data_[(i * 23 % n_) * dim_ + j] + 0.01f;
    }
  }
  auto d_queries  = test::to_device(res_, queries, nq, dim_);
  const auto dist = rt::brute_force_distances<float>(
    res_, d_data_.data_handle(), n_, d_queries.data_handle(), nq, dim_, DistanceType::L2Expanded);
  auto d_radii = test::to_device(res_, rt::kth_radii(dist, n_, nq, DistanceType::L2Expanded, 1000));
  raft::resources small;
  raft::resource::set_workspace_to_pool_resource(small, size_t{24} << 20);
  for (bool exact : {false, true}) {
    SCOPED_TRACE(exact);
    range_search_params sp;
    sp.exact = exact;
    auto run = [&]() {
      auto csr = raft::make_device_csr_matrix<float, int64_t, int64_t, int64_t>(small, nq, n_);
      range_search(small,
                   sp,
                   *index_,
                   raft::make_const_mdspan(d_queries.view()),
                   raft::make_const_mdspan(d_radii.view()),
                   std::nullopt,
                   csr);
      return rt::to_host_csr(small, csr);
    };
    index_->update_levels(res_, attach(2));
    const auto expected = run();
    index_->update_levels(res_, level_file{file_.path, io_mode::buffered});
    auto& src = *index_->level_file_data();
    // the planner keeps this workspace's batches to a few queries, whose gathers fit its quarter:
    // bound the gathers lower, as a small workspace would, so that every refine level splits
    src.gather_bytes_limit = uint64_t{1} << 20;
    rt::expect_identical(run(), expected);
    // the budget split the levels' gathers into query ranges (each split level ran on two or more)
    EXPECT_GT(src.split_levels.load(), 0u);
    EXPECT_GE(src.query_ranges.load(), 2 * src.split_levels.load());
  }
}

/** A stream that can only be read forward (no seek, no tell). */
struct forward_only_buf : std::streambuf {
  explicit forward_only_buf(std::string s) : s_(std::move(s))
  {
    setg(s_.data(), s_.data(), s_.data() + s_.size());
  }
  std::string s_;
};

/**
 * `deserialize` with a level file allocates no memory for the levels the file serves: their arrays
 * are skipped (in a stream and a forward-only stream; a file read through kvikio is the test
 * DeserializeAFileWithALevelFile), and the index answers as with pinned levels. Without a level
 * file nor host levels, a search fails.
 */
TEST_F(IvfRabitqLevelFileTest, DeserializeWithALevelFileAllocatesNoLevels)
{
  const auto expected = run_cases(*index_);
  const auto bytes    = serialized(res_, *index_);
  write_level_file(res_, *index_, file_.path);
  const auto host_levels = static_cast<uint64_t>(index_->level_bytes(1) + index_->level_bytes(2));
  EXPECT_GE(index_->pinned_bytes(), host_levels);
  const auto level1 = static_cast<uint64_t>(index_->level_bytes(1));
  for (const auto& a : {attach_case{io_mode::buffered, 0},
                        attach_case{io_mode::direct, 0},
                        attach_case{io_mode::buffered, 1},
                        attach_case{io_mode::buffered, 2}}) {
    for (int from : {0, 1}) {  // a stream, a forward-only stream (a file: DeserializeAFile...)
      SCOPED_TRACE(describe(a) + " " + std::to_string(from));
      bitplane_index<float, int64_t> loaded(res_);
      const level_file lf = attach(a.host, a.mode);
      if (from == 1) {
        forward_only_buf buf(bytes);
        std::istream is(&buf);
        deserialize(res_, is, &loaded, 1, memory_placement::device, lf);
      } else {
        std::stringstream ss(bytes);
        deserialize(res_, ss, &loaded, 1, memory_placement::device, lf);
      }
      EXPECT_EQ(loaded.host_levels(), a.host);
      if (a.host == 2) {
        EXPECT_GE(loaded.pinned_bytes(), host_levels);
        EXPECT_LE(loaded.pinned_bytes(), host_levels + 4096);
        EXPECT_TRUE(loaded.level_file_data() == nullptr);
      } else if (a.host == 1) {
        EXPECT_GE(loaded.pinned_bytes(), level1);
        EXPECT_LE(loaded.pinned_bytes(), level1 + 4096);
        EXPECT_TRUE(loaded.level_data(1) != nullptr);
        EXPECT_TRUE(loaded.level_data(2) == nullptr);
        EXPECT_TRUE(loaded.level_file_data() != nullptr);
      } else {
        EXPECT_EQ(loaded.pinned_bytes(), 0u) << "no pinned memory for the levels on the file";
        EXPECT_TRUE(loaded.level_data(1) == nullptr);
        EXPECT_TRUE(loaded.level_file_data() != nullptr);
      }
      loaded.update_rows(res_, raft::make_const_mdspan(d_data_.view()));
      expect_same(run_cases(loaded), expected);
    }
  }
  // level 1 in device memory: the file serves level 2 only
  {
    std::stringstream ss(bytes);
    bitplane_index<float, int64_t> two(res_);
    deserialize(res_, ss, &two, 2, memory_placement::device, level_file{file_.path});
    EXPECT_TRUE(two.level_data(1) != nullptr);
    EXPECT_TRUE(two.level_data(2) == nullptr);
    EXPECT_EQ(two.pinned_bytes(), 0u);
    two.update_rows(res_, raft::make_const_mdspan(d_data_.view()));
    expect_same(run_cases(two), expected);
  }
  // every level in device memory (nothing for a level file to serve), another index's level file
  {
    std::stringstream ss(bytes);
    bitplane_index<float, int64_t> all(res_);
    EXPECT_THROW(deserialize(res_, ss, &all, 3, std::nullopt, level_file{file_.path}),
                 raft::logic_error);
  }
  {
    auto ip    = ip_;
    ip.n_lists = 16;
    auto other = build(res_, ip, raft::make_const_mdspan(d_data_.view()));
    std::stringstream ss(serialized(res_, other));
    bitplane_index<float, int64_t> wrong(res_);
    EXPECT_THROW(deserialize(res_, ss, &wrong, 1, std::nullopt, level_file{file_.path}),
                 raft::logic_error);
  }
  // an index without its host levels and no level file: a search fails
  bitplane_index<float, int64_t> bare(res_,
                                      DistanceType::L2Expanded,
                                      n_,
                                      dim_,
                                      32,
                                      {2, 2, 2},
                                      rotation_kind::fht_kac,
                                      factor_dtype::float32,
                                      1,
                                      memory_placement::device,
                                      record_layout::aligned,
                                      false);
  EXPECT_EQ(bare.pinned_bytes(), 0u);
  EXPECT_TRUE(bare.level_data(1) == nullptr);
  bare.update_rows(res_, raft::make_const_mdspan(d_data_.view()));
  EXPECT_THROW(
    search_levels(res_, bare, d_queries_, d_radii_, false, 0, cuvs::neighbors::range_select::any),
    raft::logic_error);
}

/**
 * Attaching the level file again with other host_levels moves the refine levels between pinned
 * host memory and the file, in every order: each attach holds pinned memory for exactly its host
 * levels (one that pins more levels than the attach before it allocates a larger array instead of
 * reading into the smaller one), and every placement gives the answers of the levels as built.
 */
TEST_F(IvfRabitqLevelFileTest, HostLevelsTransitions)
{
  const auto expected = run_cases(*index_);
  write_level_file(res_, *index_, file_.path);
  const uint64_t ids      = static_cast<uint64_t>(n_) * sizeof(id_map_type);  // the host id map
  const uint64_t level[3] = {0,
                             static_cast<uint64_t>(index_->level_bytes(1)),
                             static_cast<uint64_t>(index_->level_bytes(2))};
  for (uint32_t host : {1u, 0u, 1u, 2u, 1u, 2u, 0u, 2u}) {
    SCOPED_TRACE(host);
    index_->update_levels(res_, attach(host, host == 1 ? io_mode::direct : io_mode::buffered));
    EXPECT_EQ(index_->host_levels(), host);
    uint64_t want = ids;
    for (uint32_t k = 1; k <= host; k++) {
      want += level[k];
    }
    EXPECT_GE(index_->pinned_bytes(), want);
    EXPECT_LE(index_->pinned_bytes(), want + (host > 0 ? 4096 : 0));
    for (uint32_t k = 1; k < 3; k++) {
      EXPECT_EQ(index_->level_data(k) == nullptr, k > host) << "level " << k;
    }
    EXPECT_EQ(index_->level_file_data() == nullptr, host == 2);
    expect_same(run_cases(*index_), expected);
  }
}

/**
 * An attach whose host-level read fails also drops the level file the index had attached before
 * (no source of the earlier attach is left next to the dropped levels): a search fails until a
 * later attach, which then answers as before.
 */
TEST_F(IvfRabitqLevelFileTest, AFailedAttachDropsTheEarlierFile)
{
  const auto expected = run_cases(*index_);
  write_level_file(res_, *index_, file_.path);
  index_->update_levels(res_, attach(0));
  ASSERT_TRUE(index_->level_file_data() != nullptr);
  detail::bitplane::level_read_test_failures() = 1;
  EXPECT_THROW(index_->update_levels(res_, attach(1)), raft::logic_error);
  EXPECT_EQ(detail::bitplane::level_read_test_failures().load(), 0);
  EXPECT_TRUE(index_->level_file_data() == nullptr);
  EXPECT_EQ(index_->host_levels(), 0u);
  EXPECT_TRUE(index_->level_data(1) == nullptr);
  EXPECT_THROW(search_levels(
                 res_, *index_, d_queries_, d_radii_, false, 0, cuvs::neighbors::range_select::any),
               raft::logic_error);
  index_->update_levels(res_, attach(1));
  expect_same(run_cases(*index_), expected);
}

/** A search of no query reads nothing from the level file and returns an empty result. */
TEST_F(IvfRabitqLevelFileTest, EmptyCallsReadNothing)
{
  write_level_file(res_, *index_, file_.path);
  index_->update_levels(res_, attach(1));
  auto none_q       = raft::make_device_matrix<float, int64_t>(res_, 0, dim_);
  auto none_r       = raft::make_device_vector<float, int64_t>(res_, 0);
  const auto& src   = *index_->level_file_data();
  const uint64_t r2 = src.records_read[2].load();
  using cuvs::neighbors::range_select;
  for (const auto& got :
       {search_levels(res_, *index_, none_q, none_r, false, 0, range_select::any),
        search_levels(res_, *index_, none_q, none_r, true, 0, range_select::any),
        search_levels(res_, *index_, none_q, none_r, false, 5, range_select::best),
        search_levels(res_, *index_, none_q, none_r, false, 1, range_select::any)}) {
    EXPECT_EQ(got.csr.offsets, std::vector<int64_t>{0});
    EXPECT_TRUE(got.csr.indices.empty());
    EXPECT_TRUE(got.status.empty());
    EXPECT_TRUE(got.totals.empty());
  }
  EXPECT_EQ(src.records_read[1].load(), 0u);
  EXPECT_EQ(src.records_read[2].load(), r2);
}

/**
 * `bitplane_memory` with host_levels places the refine levels as an attach with them does: the
 * index then holds the estimate's pinned host memory (its host levels and its host id map, and
 * 4 KiB for the host levels' alignment), and the levels after them are the estimate's file bytes.
 */
TEST_F(IvfRabitqLevelFileTest, EstimateHostLevels)
{
  write_level_file(res_, *index_, file_.path);
  const uint64_t level[3] = {0,
                             static_cast<uint64_t>(index_->level_bytes(1)),
                             static_cast<uint64_t>(index_->level_bytes(2))};
  for (uint32_t host : {0u, 1u, 2u}) {
    SCOPED_TRACE(host);
    const auto est = bitplane_memory(n_, dim_, ip_, sizeof(float), host);
    ASSERT_EQ(est.levels.size(), 3u);
    EXPECT_EQ(est.levels[0].placement, level_placement::device);
    uint64_t file = 0;
    for (uint32_t k = 1; k < 3; k++) {
      EXPECT_EQ(est.levels[k].placement, k <= host ? level_placement::host : level_placement::file)
        << "level " << k;
      if (k > host) { file += level[k]; }
    }
    EXPECT_EQ(est.file_bytes, file);
    index_->update_levels(res_, attach(host));
    EXPECT_GE(index_->pinned_bytes(), est.host_bytes);
    EXPECT_LE(index_->pinned_bytes(), est.host_bytes + 4096);
  }
  const auto as_built = bitplane_memory(n_, dim_, ip_, sizeof(float));
  EXPECT_EQ(as_built.host_bytes, bitplane_memory(n_, dim_, ip_, sizeof(float), 2).host_bytes);
  EXPECT_EQ(as_built.file_bytes, 0u);
  EXPECT_THROW(bitplane_memory(n_, dim_, ip_, sizeof(float), 3), raft::logic_error);
}

}  // namespace cuvs::neighbors::ivf_rabitq
