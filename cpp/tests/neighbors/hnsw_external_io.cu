/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../src/neighbors/detail/cagra/ace_external_plan.hpp"
#include "../../src/neighbors/detail/hnsw.hpp"
#include "../../src/neighbors/detail/hnsw/external_format.hpp"
#include "../../src/neighbors/detail/hnsw/external_translate.hpp"
#include "../../src/neighbors/detail/hnsw/external_workspace.hpp"
#include "../../src/neighbors/detail/hnsw/serialize_layout.hpp"

#include <gtest/gtest.h>
#include <hnswlib/hnswalg.h>
#include <hnswlib/hnswlib.h>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <limits>
#include <sstream>
#include <string>
#include <tuple>
#include <unistd.h>
#include <vector>

namespace cuvs::neighbors::hnsw::detail::external {
namespace {

class temporary_directory {
 public:
  temporary_directory()
  {
    static uint64_t sequence = 0;
    do {
      path_ = std::filesystem::temp_directory_path() /
              ("cuvs-hnsw-external-test-" + std::to_string(::getpid()) + "-" +
               std::to_string(sequence++));
    } while (!std::filesystem::create_directory(path_));
  }
  ~temporary_directory()
  {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }
  const std::filesystem::path& path() const noexcept { return path_; }

 private:
  std::filesystem::path path_;
};

TEST(HnswExternalPlan, BigannStageSize)
{
  cagra::detail::ace_external_plan_input input;
  input.rows                   = 1'000'000'000;
  input.dim                    = 128;
  input.element_size           = sizeof(uint8_t);
  input.M                      = 24;
  input.graph_degree           = 48;
  input.intermediate_degree    = 72;
  input.requested_partitions   = 64;
  input.available_host_bytes   = uint64_t{2} << 40;
  input.available_device_bytes = uint64_t{2} << 40;
  input.hierarchy              = true;

  auto plan = cagra::detail::make_ace_external_plan<uint32_t>(input);
  EXPECT_EQ(plan.stage_bytes, 272'000'000'000ULL);
}

TEST(HnswHostMemory, EstimateIncludesRuntimeAndHierarchyStorage)
{
  constexpr int64_t rows = 1'000;
  constexpr int64_t dim  = 128;
  constexpr int degree   = 48;
  const auto base_file_bytes =
    rows * (sizeof(uint32_t) + degree * sizeof(uint32_t) + dim * sizeof(float) + sizeof(size_t));
  auto base_only = cuvs::neighbors::hnsw::detail::estimate_hnsw_host_memory<float>(
    rows, dim, degree, cuvs::distance::DistanceType::L2Expanded, HnswHierarchy::NONE, 200);
  auto with_hierarchy = cuvs::neighbors::hnsw::detail::estimate_hnsw_host_memory<float>(
    rows, dim, degree, cuvs::distance::DistanceType::L2Expanded, HnswHierarchy::GPU, 200);
  EXPECT_GT(base_only, base_file_bytes);
  EXPECT_GT(with_hierarchy, base_only);
}

TEST(HnswExternalRouting, AceFallbackCanStayInMemory)
{
  raft::resources res;
  index_params params;
  params.M         = 32;
  params.hierarchy = HnswHierarchy::CPU;
  cagra::index_params cagra_params;
  cagra_params.graph_degree              = 64;
  cagra_params.intermediate_graph_degree = 96;
  graph_build_params::ace_params ace;
  ace.max_host_memory_gb = 0.5;
  auto plan              = [&](int64_t rows) {
    return plan_external_hnsw<float, uint32_t>(res, params, cagra_params, ace, rows, 128);
  };

  // Falling back to ACE does not require the disk-only writer or exclude CPU hierarchies.
  EXPECT_FALSE(plan(5000).has_value());
  ace.use_disk = true;
  EXPECT_THROW(plan(5000), raft::logic_error);
  params.hierarchy = HnswHierarchy::GPU;
  EXPECT_TRUE(plan(5000).has_value());
  EXPECT_FALSE(plan(4).has_value());
  params.output_format = HnswOutputFormat::GRAPH_ONLY;
  EXPECT_FALSE(plan(5000).has_value());
}

TEST(HnswExternalPlan, OverflowAndHardCap)
{
  cagra::detail::ace_external_plan_input input;
  input.rows                   = std::numeric_limits<uint32_t>::max();
  input.dim                    = std::numeric_limits<uint64_t>::max();
  input.element_size           = sizeof(float);
  input.M                      = 32;
  input.graph_degree           = 64;
  input.intermediate_degree    = 96;
  input.available_host_bytes   = uint64_t{1} << 30;
  input.available_device_bytes = uint64_t{1} << 30;
  EXPECT_THROW(cagra::detail::make_ace_external_plan<uint32_t>(input), raft::logic_error);

  EXPECT_THROW(cagra::detail::external_checked_mul(
                 std::numeric_limits<uint64_t>::max(), uint64_t{2}, "test overflow"),
               raft::logic_error);

  input.rows                   = 10'000;
  input.dim                    = 128;
  input.available_host_bytes   = 1;
  input.available_device_bytes = 1;
  EXPECT_THROW(cagra::detail::make_ace_external_plan<uint32_t>(input), raft::logic_error);
}

TEST(HnswExternalPlan, PartitionsIncreaseMonotonically)
{
  cagra::detail::ace_external_plan_input input;
  input.rows                   = 1'000'000;
  input.dim                    = 128;
  input.element_size           = sizeof(float);
  input.M                      = 24;
  input.graph_degree           = 48;
  input.intermediate_degree    = 72;
  input.available_host_bytes   = uint64_t{8} << 30;
  input.available_device_bytes = uint64_t{8} << 30;
  auto roomy                   = cagra::detail::make_ace_external_plan<uint32_t>(input);
  input.available_host_bytes   = uint64_t{2} << 30;
  input.available_device_bytes = uint64_t{2} << 30;
  auto tight                   = cagra::detail::make_ace_external_plan<uint32_t>(input);
  EXPECT_GE(tight.partitions, roomy.partitions);
  EXPECT_EQ(roomy.queue_depth, 2);
  EXPECT_LE(tight.queue_depth, roomy.queue_depth);
  EXPECT_LE(tight.host_peak_bytes, input.available_host_bytes * 4 / 5);
  EXPECT_LE(tight.device_peak_bytes, input.available_device_bytes * 4 / 5);

  input.requested_partitions   = input.rows;
  input.available_host_bytes   = uint64_t{64} << 30;
  input.available_device_bytes = uint64_t{64} << 30;
  auto clamped                 = cagra::detail::make_ace_external_plan<uint32_t>(input);
  EXPECT_LE(clamped.partitions,
            cagra::detail::external_maximum_partitions(input.rows, input.intermediate_degree));
  EXPECT_GT(cagra::detail::external_div_rounding_up(2 * input.rows, clamped.partitions),
            input.intermediate_degree);

  input.requested_partitions = input.rows + 1;
  EXPECT_THROW(cagra::detail::make_ace_external_plan<uint32_t>(input), raft::logic_error);
}

TEST(HnswExternalPlan, OutputBufferFitsRemainingDeviceMemory)
{
  cagra::detail::ace_external_plan_input input;
  input.rows                   = 1'000'000;
  input.dim                    = 128;
  input.element_size           = sizeof(float);
  input.M                      = 24;
  input.graph_degree           = 48;
  input.intermediate_degree    = 72;
  input.available_host_bytes   = uint64_t{8} << 30;
  input.available_device_bytes = uint64_t{432} << 20;
  auto plan                    = cagra::detail::make_ace_external_plan<uint32_t>(input);
  EXPECT_LT(plan.hnsw_output_buffer_bytes, uint64_t{64} << 20);
  EXPECT_LE(plan.host_peak_bytes, plan.host_budget_bytes);
  EXPECT_LE(plan.device_peak_bytes, plan.device_budget_bytes);
}

cagra::detail::ace_external_plan_input workspace_input()
{
  cagra::detail::ace_external_plan_input input;
  input.rows                   = 1'000'000;
  input.dim                    = 128;
  input.element_size           = sizeof(float);
  input.M                      = 32;
  input.graph_degree           = 64;
  input.intermediate_degree    = 96;
  input.available_host_bytes   = uint64_t{8} << 30;
  input.available_device_bytes = uint64_t{128} << 20;
  return input;
}

TEST(HnswExternalPlan, UsesGraphIndexWidth)
{
  auto input                   = workspace_input();
  input.available_device_bytes = uint64_t{8} << 30;
  const auto plan              = cagra::detail::make_ace_external_plan<uint64_t>(input);
  const auto record_bytes      = input.dim * input.element_size + 2 * sizeof(uint64_t);
  EXPECT_EQ(plan.stage_bytes, 2 * input.rows * record_bytes);
  EXPECT_EQ(plan.host_reader_per_occurrence, record_bytes);
  const auto workspace = cagra::helpers::optimize_workspace_size(plan.max_occurrences,
                                                                 input.graph_degree,
                                                                 input.intermediate_degree,
                                                                 sizeof(uint64_t),
                                                                 input.guarantee_connectivity);
  EXPECT_EQ(plan.device_fixed_bytes, std::get<3>(workspace));
}

TEST(HnswExternalPlan, RejectsOversizedStageMetadata)
{
  auto input                   = workspace_input();
  input.rows                   = 20'000'000;
  input.dim                    = 8;
  input.element_size           = sizeof(int8_t);
  input.M                      = 16;
  input.graph_degree           = 32;
  input.intermediate_degree    = 48;
  input.requested_partitions   = 20'000;
  input.available_host_bytes   = uint64_t{4} << 20;
  input.available_device_bytes = uint64_t{8} << 30;
  input.stage_file_bytes       = stage_file_bytes<int8_t, uint32_t>(32);
  ASSERT_GT(2 * input.requested_partitions * sizeof(stage_header), input.available_host_bytes);
  EXPECT_THROW(cagra::detail::make_ace_external_plan<uint32_t>(input), raft::logic_error);
  EXPECT_THROW(
    cagra::detail::external_metadata_bytes<uint32_t>(UINT64_MAX, 0, input.stage_file_bytes),
    raft::logic_error);
}

TEST(HnswExternalPlan, BoundsLiveHierarchyBuffers)
{
  auto input                   = workspace_input();
  input.rows                   = 5000;
  input.requested_partitions   = 4;
  input.available_host_bytes   = uint64_t{128} << 20;
  input.available_device_bytes = uint64_t{8} << 30;
  input.stage_file_bytes       = stage_file_bytes<float, uint32_t>(32);
  for (bool hierarchy : {false, true}) {
    input.hierarchy = hierarchy;
    auto summary    = hierarchy ? summarize_hierarchy(input.rows, input.M) : hierarchy_summary{};
    for (auto depth : {1u, 2u}) {
      input.requested_queue_depth = depth;
      const auto plan             = cagra::detail::make_ace_external_plan<uint32_t>(input);
      ASSERT_EQ(plan.queue_depth, depth);
      const auto capacity = level_writer_capacity(summary, plan);
      uint64_t writers    = 0;
      for (auto count : summary.active_by_level) {
        writers += capacity;
        if (count <= plan.global_upper_level_max_rows) { writers += capacity; }
      }
      EXPECT_LE(writers, plan.level_writer_bytes);
      const auto metadata =
        2 * plan.partitions * input.stage_file_bytes + (plan.partitions + 1) * sizeof(uint32_t);
      const auto active   = plan.host_fixed_bytes + plan.max_occurrences * plan.host_per_occurrence;
      const auto queued   = (depth - 1) * plan.max_occurrences * plan.host_reader_per_occurrence;
      const auto resident = metadata + writers + active + queued + plan.preferred_buffer_bytes +
                            2 * plan.hnsw_output_buffer_bytes;
      EXPECT_LE(resident, plan.partition_host_peak_bytes);
      if (hierarchy) {
        ASSERT_GT(summary.max_level, 0);
        const auto record = (input.M + 1) * sizeof(uint32_t);
        const auto readers =
          (plan.level_reader_bytes / summary.max_level / record) * record * summary.max_level;
        EXPECT_LE(metadata + writers + readers + plan.hnsw_output_buffer_bytes,
                  plan.hierarchy_host_peak_bytes);
      } else {
        EXPECT_EQ(
          plan.level_writer_bytes + plan.level_reader_bytes + plan.hierarchy_host_peak_bytes, 0);
      }
      EXPECT_LE(plan.host_peak_bytes, plan.host_budget_bytes);
    }
  }
}

TEST(HnswExternalPlan, RecomputesWorkspacePerCandidate)
{
  auto input                 = workspace_input();
  input.requested_partitions = 128;
  auto requested             = cagra::detail::make_ace_external_plan<uint32_t>(input);
  ASSERT_EQ(requested.partitions, 128);
  input.requested_partitions = 0;
  auto automatic             = cagra::detail::make_ace_external_plan<uint32_t>(input);
  ASSERT_EQ(automatic.partitions, requested.partitions);
  EXPECT_EQ(automatic.host_peak_bytes, requested.host_peak_bytes);
  EXPECT_EQ(automatic.device_peak_bytes, requested.device_peak_bytes);
  EXPECT_LE(automatic.device_peak_bytes, automatic.device_budget_bytes);
  input.available_device_bytes = uint64_t{1} << 20;
  EXPECT_THROW(cagra::detail::make_ace_external_plan<uint32_t>(input), raft::logic_error);
}

TEST(HnswExternalPlan, WorkspaceBatchBoundary)
{
  auto input                   = workspace_input();
  input.available_device_bytes = uint64_t{8} << 30;
  for (auto rows : {87'381u, 87'382u}) {
    input.rows                   = rows;
    input.requested_partitions   = 2;
    input.guarantee_connectivity = rows % 2;
    auto plan                    = cagra::detail::make_ace_external_plan<uint32_t>(input);
    ASSERT_EQ(plan.max_occurrences, 3 * rows);
    auto [host, device, host_fixed, device_fixed] =
      cagra::helpers::optimize_workspace_size(plan.max_occurrences,
                                              input.graph_degree,
                                              input.intermediate_degree,
                                              sizeof(uint32_t),
                                              input.guarantee_connectivity);
    EXPECT_EQ(plan.host_fixed_bytes, host_fixed);
    EXPECT_EQ(plan.device_fixed_bytes, device_fixed);
    auto host_row = input.dim * input.element_size + (input.graph_degree + 2) * sizeof(uint32_t) +
                    sizeof(uint8_t);
    auto device_row = input.dim * input.element_size +
                      (input.graph_degree + input.intermediate_degree + 1) * sizeof(uint32_t);
    EXPECT_GE((plan.host_per_occurrence - host_row) * plan.max_occurrences, host - host_fixed);
    EXPECT_GE((plan.device_per_occurrence - device_row) * plan.max_occurrences,
              device - device_fixed);
  }
}

TEST(HnswExternalPlan, ReservesMinimumBuffersBeforeChoosingPartitions)
{
  cagra::detail::ace_external_plan_input input;
  input.rows                   = 10'000;
  input.dim                    = 128;
  input.element_size           = sizeof(float);
  input.M                      = 24;
  input.graph_degree           = 48;
  input.intermediate_degree    = 72;
  input.available_host_bytes   = uint64_t{8} << 30;
  input.available_device_bytes = uint64_t{8} << 30;
  auto roomy                   = cagra::detail::make_ace_external_plan<uint32_t>(input);
  const uint64_t partition_bytes =
    roomy.max_occurrences * roomy.device_per_occurrence + roomy.device_fixed_bytes;
  // Leave less than the minimum graph chunk after two partitions' skew allowance.
  input.available_device_bytes = partition_bytes * 5 / 4;
  auto tight                   = cagra::detail::make_ace_external_plan<uint32_t>(input);
  EXPECT_GT(tight.partitions, roomy.partitions);
  EXPECT_LE(tight.device_peak_bytes, tight.device_budget_bytes);

  input.available_device_bytes = uint64_t{8} << 30;
  const uint64_t host_partition_bytes =
    roomy.max_occurrences * roomy.host_per_occurrence + roomy.host_fixed_bytes;
  input.available_host_bytes = host_partition_bytes * 5 / 4;
  auto host_tight            = cagra::detail::make_ace_external_plan<uint32_t>(input);
  EXPECT_GT(host_tight.partitions, roomy.partitions);
  EXPECT_LE(host_tight.host_peak_bytes, host_tight.host_budget_bytes);
}

TEST(HnswExternalPlan, SampleRangesAreBoundedAndMonotonic)
{
  auto sample = cagra::detail::make_external_sample_ranges(10'003, 1'001);
  ASSERT_LE(sample.size(), 16);
  uint64_t sampled      = 0;
  uint64_t previous_end = 0;
  for (const auto& range : sample) {
    EXPECT_GT(range.count, 0);
    EXPECT_GE(range.start, previous_end);
    EXPECT_LE(range.start + range.count, 10'003);
    sampled += range.count;
    previous_end = range.start + range.count;
  }
  EXPECT_EQ(sampled, 1'001);

  auto single = cagra::detail::make_external_sample_ranges(100, 1);
  ASSERT_EQ(single.size(), 1);
  EXPECT_EQ(single[0].start, 49);
  EXPECT_EQ(single[0].count, 1);
}

TEST(HnswExternalConversion, CopiesAndConvertsRows)
{
  std::array<float, 4> float_source{1.0f, -2.0f, 3.5f, 4.0f};
  std::array<float, 4> float_destination{};
  copy_rows_as_float(float_source.data(), float_destination.data(), 2, 2);
  EXPECT_EQ(float_destination, float_source);

  std::array<int8_t, 4> int_source{1, -2, 3, 4};
  std::array<float, 4> converted{};
  copy_rows_as_float(int_source.data(), converted.data(), 1, int_source.size());
  EXPECT_EQ(converted, (std::array<float, 4>{1.0f, -2.0f, 3.0f, 4.0f}));

  EXPECT_THROW(
    copy_rows_as_float(float_source.data(), float_destination.data(), uint64_t{1} << 63, 2),
    std::overflow_error);
}

TEST(HnswExternalFormat, RoundTripAndTruncation)
{
  temporary_directory directory;
  auto path = directory.path() / "core.stage";
  cuvs::util::file_descriptor fd(path.string(), O_CREAT | O_EXCL | O_RDWR, 0600);
  auto header = make_stage_header<float>(
    stage_kind::core, 3, 7, 0, 2 * sizeof(uint32_t) + 3 * sizeof(float), 123);
  header.committed_records = 1;
  ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(expected_file_size(header))), 0);
  write_stage_header(fd.get(), header);
  std::array<std::byte, 2 * sizeof(uint32_t) + 3 * sizeof(float)> record{};
  uint32_t label = 9;
  std::memcpy(record.data(), &label, sizeof(label));
  pwrite_all(fd.get(), record.data(), record.size(), stage_data_offset);

  auto decoded = read_stage_header(fd.get());
  EXPECT_NO_THROW(validate_stage_header(
    decoded, stage_kind::core, element_kind::f32, sizeof(float), 3, 7, 0, record.size(), 123));
  EXPECT_NO_THROW(validate_stage_file_size(fd.get(), decoded));
  ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(expected_file_size(header) - 1)), 0);
  EXPECT_THROW(validate_stage_file_size(fd.get(), decoded), raft::logic_error);
}

TEST(HnswExternalFormat, ShortReadIsCatchable)
{
  temporary_directory directory;
  auto path = directory.path() / "short.bin";
  cuvs::util::file_descriptor fd(path.string(), O_CREAT | O_EXCL | O_RDWR, 0600);
  uint8_t byte = 1;
  pwrite_all(fd.get(), &byte, sizeof(byte), 0);
  std::array<uint8_t, 2> output{};
  EXPECT_THROW(pread_all(fd.get(), output.data(), output.size(), 0), std::runtime_error);
}

TEST(HnswExternalFormat, WriteFailureIsCatchable)
{
  if (!std::filesystem::exists("/dev/full")) { GTEST_SKIP() << "/dev/full is unavailable"; }
  cuvs::util::file_descriptor fd("/dev/full", O_WRONLY);
  uint8_t byte = 1;
  EXPECT_THROW(pwrite_all(fd.get(), &byte, sizeof(byte), 0), std::runtime_error);
}

TEST(HnswExternalStage, RoundRobinAssignmentsRemainBuffered)
{
  temporary_directory directory;
  external_workspace workspace(directory.path(), 23);
  constexpr uint32_t partitions = 16;
  constexpr uint32_t dimension  = 4;
  stage_buffer_pool<float, uint32_t> stages(
    workspace, dimension, partitions, uint64_t{64} << 10, uint64_t{64} << 10, 23);
  std::array<float, dimension> vector{};
  for (uint32_t row = 0; row < 100; ++row) {
    uint32_t partition = row % partitions;
    stages.append_core(partition, row, vector.data());
    stages.append_spill((partition + 1) % partitions, partition, row / partitions, vector.data());
  }
  stages.finalize();
  EXPECT_LE(stages.write_requests(), 2 * partitions)
    << "round-robin assignment should retain one buffer per stage file";
}

TEST(HnswExternalStage, BufferedReaderReusesFileAcrossRefills)
{
  temporary_directory directory;
  external_workspace workspace(directory.path(), 29);
  constexpr uint32_t dimension = 4;
  stage_buffer_pool<float, uint32_t> stages(
    workspace, dimension, 1, uint64_t{64} << 10, uint64_t{64} << 10, 29);
  std::array<float, dimension> vector{};
  for (uint32_t row = 0; row < 3; ++row) {
    stages.append_core(0, row, vector.data());
  }
  stages.finalize();

  cuvs::util::file_descriptor fd(stages.core(0).path.string(), O_RDONLY);
  auto header = read_stage_header(fd.get());
  buffered_stage_reader reader(fd, header, static_cast<size_t>(header.record_size));
  const std::byte* record = nullptr;
  for (uint32_t row = 0; row < 3; ++row) {
    ASSERT_TRUE(reader.next(record));
    uint32_t label = 0;
    std::memcpy(&label, record, sizeof(label));
    EXPECT_EQ(label, row);
  }
  EXPECT_FALSE(reader.next(record));
  EXPECT_EQ(reader.read_requests(), 3);
}

struct trusted_stages {
  temporary_directory directory;
  external_workspace workspace{directory.path(), 31};
  stage_buffer_pool<float, uint32_t> pool{workspace, 4, 2, 4096, 1024, 31};
  std::vector<uint32_t> prefixes{0, 1, 2};
  uint64_t record_size = pool.record_size();
  uint64_t fingerprint = 31;
  std::array<float, 4> first{1, 2, 3, 4};
  std::array<float, 4> second{5, 6, 7, 8};

  explicit trusted_stages(bool empty_core = false)
  {
    if (empty_core) {
      prefixes = {0, 0, 1};
    } else {
      pool.append_core(0, 0, first.data());
      pool.append_spill(1, 0, 0, first.data());
    }
    pool.append_core(1, empty_core ? 0 : 1, second.data());
    pool.append_spill(0, 1, 0, second.data());
    pool.finalize();
  }

  auto read(uint32_t partition = 0)
  {
    external_io_counters io;
    return read_resident_partition<float>(pool.core(partition),
                                          pool.spill(partition),
                                          partition,
                                          prefixes,
                                          record_size,
                                          fingerprint,
                                          1024,
                                          io);
  }

  void expect_rejection(uint32_t partition = 0)
  {
    EXPECT_THROW(read(partition), raft::logic_error);
    EXPECT_FALSE(std::filesystem::exists(workspace.final_path()));
  }
};

TEST(HnswExternalStage, PreservesWideIdsBeforeSerialization)
{
  temporary_directory directory;
  external_workspace workspace(directory.path(), 31);
  stage_buffer_pool<float, uint64_t> stages(workspace, 1, 2, 4096, 1024, 31);
  constexpr uint64_t id = uint64_t{1} << 32;
  const float value     = 42;
  stages.append_core(1, id, &value);
  stages.append_spill(1, 0, id, &value);
  stages.finalize();

  // Simulate a large first partition without allocating its rows.
  const std::vector<uint64_t> prefixes{0, id + 1, id + 2};
  external_io_counters io;
  auto resident = read_resident_partition<float>(
    stages.core(1), stages.spill(1), 1, prefixes, stages.record_size(), 31, 1024, io);
  EXPECT_EQ(resident.core_labels, (std::vector<uint64_t>{id}));
  EXPECT_EQ(resident.local_to_global, (std::vector<uint64_t>{id + 1, id}));
}

TEST(HnswExternalStage, ReadsTrustedPartition)
{
  trusted_stages stages;
  auto resident = stages.read();
  EXPECT_EQ(resident.core_rows, 1);
  EXPECT_EQ(resident.core_labels, (std::vector<uint32_t>{0}));
  EXPECT_EQ(resident.local_to_global, (std::vector<uint32_t>{0, 1}));
  for (size_t col = 0; col < 4; ++col) {
    EXPECT_EQ(resident.vectors(0, col), stages.first[col]);
    EXPECT_EQ(resident.vectors(1, col), stages.second[col]);
  }
  trusted_stages empty(true);
  auto spill_only = empty.read();
  EXPECT_EQ(spill_only.core_rows, 0);
  EXPECT_TRUE(spill_only.core_labels.empty());
  EXPECT_EQ(spill_only.local_to_global, (std::vector<uint32_t>{0}));
}

TEST(HnswExternalStage, RejectsMismatchedMetadata)
{
  {
    trusted_stages stages;
    for (auto state : {&stages.pool.core(0), &stages.pool.spill(0)}) {
      cuvs::util::file_descriptor fd(state->path.string(), O_RDWR);
      auto header = state->header;
      --header.dimension;
      write_stage_header(fd.get(), header);
    }
    stages.expect_rejection();
  }
  for (bool spill : {false, true}) {
    trusted_stages stages;
    const auto& state = spill ? stages.pool.spill(0) : stages.pool.core(0);
    {
      cuvs::util::file_descriptor fd(state.path.string(), O_RDWR);
      auto header              = state.header;
      header.committed_records = 0;
      write_stage_header(fd.get(), header);
      ASSERT_EQ(::ftruncate(fd.get(), static_cast<off_t>(expected_file_size(header))), 0);
    }
    stages.expect_rejection();
  }
  trusted_stages wrong_size;
  ++wrong_size.record_size;
  wrong_size.expect_rejection();
  trusted_stages wrong_fingerprint;
  ++wrong_fingerprint.fingerprint;
  wrong_fingerprint.expect_rejection();
}

TEST(HnswExternalStage, RejectsInvalidRowMetadata)
{
  trusted_stages intervals;
  intervals.prefixes = {0};
  intervals.expect_rejection();
  intervals.prefixes = {0, 2, 1};
  intervals.expect_rejection(1);
  intervals.prefixes = {0, 0, 2};
  intervals.expect_rejection();

  for (bool spill : {false, true}) {
    trusted_stages stages;
    const auto& state = spill ? stages.pool.spill(0) : stages.pool.core(0);
    {
      cuvs::util::file_descriptor fd(state.path.string(), O_RDWR);
      uint32_t invalid = spill ? 1 : 2;
      pwrite_all(
        fd.get(), &invalid, sizeof(invalid), stage_data_offset + (spill ? sizeof(uint32_t) : 0));
    }
    stages.expect_rejection();
  }
}

TEST(HnswExternalGraph, OwnerTranslationIsPartitionLocal)
{
  std::vector<uint32_t> prefixes{0, 3, 7, 10};
  EXPECT_EQ(external_owner_id(prefixes, 0, 2), 2);
  EXPECT_EQ(external_owner_id(prefixes, 1, 3), 6);
  EXPECT_EQ(external_owner_id(prefixes, 2, 2), 9);
  EXPECT_THROW(external_owner_id(prefixes, 1, 4), raft::logic_error);
  EXPECT_THROW(external_owner_id(prefixes, 3, 0), raft::logic_error);
}

std::array<uint32_t, 5> translate_test_graph(std::array<uint32_t, 5> graph,
                                             std::array<uint32_t, 4> mapping = {10, 20, 30, 40})
{
  raft::resources res;
  auto device_error   = raft::make_device_vector<uint32_t, int64_t>(res, 1);
  auto device_graph   = raft::make_device_vector<uint32_t, int64_t>(res, graph.size());
  auto device_mapping = raft::make_device_vector<uint32_t, int64_t>(res, mapping.size());
  raft::copy(res,
             device_graph.view(),
             raft::make_host_vector_view<const uint32_t, int64_t>(graph.data(), graph.size()));
  raft::copy(res,
             device_mapping.view(),
             raft::make_host_vector_view<const uint32_t, int64_t>(mapping.data(), mapping.size()));
  translate_graph_ids(res,
                      device_graph.data_handle(),
                      device_graph.size(),
                      device_mapping.data_handle(),
                      device_mapping.size(),
                      device_error.data_handle());
  uint32_t error;
  raft::copy(res,
             raft::make_host_vector_view<uint32_t, int64_t>(&error, 1),
             raft::make_const_mdspan(device_error.view()));
  raft::copy(res,
             raft::make_host_vector_view<uint32_t, int64_t>(graph.data(), graph.size()),
             raft::make_const_mdspan(device_graph.view()));
  raft::resource::sync_stream(res);
  check_translation(error, 0, 0);
  return graph;
}

TEST(HnswExternalGraph, TranslatesIdsOnDevice)
{
  EXPECT_EQ(translate_test_graph({0, 2, 1, 3, UINT32_MAX}),
            (std::array<uint32_t, 5>{10, 30, 20, 40, UINT32_MAX}));
}

TEST(HnswExternalGraph, RejectsInvalidLocalIds)
{
  for (auto invalid : {4u, 7u, UINT32_MAX - 1}) {
    EXPECT_THROW(translate_test_graph({0, invalid, 3, UINT32_MAX, UINT32_MAX}), raft::logic_error);
  }
  EXPECT_THROW(translate_test_graph({0, 1, 3, UINT32_MAX, UINT32_MAX}, {10, UINT32_MAX, 30, 40}),
               raft::logic_error);
  auto valid = translate_test_graph({0, 3, UINT32_MAX, UINT32_MAX, UINT32_MAX});
  EXPECT_EQ(valid, (std::array<uint32_t, 5>{10, 40, UINT32_MAX, UINT32_MAX, UINT32_MAX}));
  EXPECT_NO_THROW(validate_graph_row(valid.data(), valid.size(), 41));
}

TEST(HnswExternalGraph, RejectsInteriorPadding)
{
  const uint32_t row[]{1, UINT32_MAX, 2};
  EXPECT_THROW(validate_graph_row(row, 3, 3), raft::logic_error);
  EXPECT_THROW(validate_graph_row(row, 1, 1), raft::logic_error);
}

TEST(HnswExternalWorkspace, AutomaticBuildsPublishIndependentOutputs)
{
  temporary_directory directory;
  auto build = [&] {
    auto path = create_automatic_build_directory(directory.path());
    external_workspace workspace(path, 17);
    auto partial   = workspace.create_partial(sizeof(uint32_t));
    uint32_t value = 42;
    pwrite_all(partial.get(), &value, sizeof(value), 0);
    workspace.publish(partial);
    return workspace.final_path();
  };

  std::vector<std::filesystem::path> outputs{build(), build()};
  auto first  = std::async(std::launch::async, build);
  auto second = std::async(std::launch::async, build);
  outputs.push_back(first.get());
  outputs.push_back(second.get());
  for (size_t i = 0; i < outputs.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      EXPECT_NE(outputs[i], outputs[j]);
    }
    cuvs::util::file_descriptor fd(outputs[i].string(), O_RDONLY);
    uint32_t value = 0;
    pread_all(fd.get(), &value, sizeof(value), 0);
    EXPECT_EQ(value, 42);
  }
}

TEST(HnswExternalWorkspace, AutomaticBuildsUseRequestedStorageRoot)
{
  temporary_directory directory;
  auto root = directory.path() / "storage" / "ace";
  auto first =
    std::async(std::launch::async, [&] { return create_automatic_build_directory(root); });
  auto second =
    std::async(std::launch::async, [&] { return create_automatic_build_directory(root); });
  std::filesystem::path first_path  = first.get();
  std::filesystem::path second_path = second.get();
  EXPECT_NE(first_path, second_path);
  EXPECT_EQ(first_path.parent_path(), root);
  EXPECT_EQ(second_path.parent_path(), root);

  auto alias = directory.path() / "fast-disk";
  std::filesystem::create_directory_symlink(root, alias);
  std::filesystem::path through_alias = create_automatic_build_directory(alias);
  EXPECT_EQ(through_alias.parent_path(), alias);
  EXPECT_EQ(std::filesystem::canonical(through_alias).parent_path(),
            std::filesystem::canonical(root));

  auto file = directory.path() / "caller-file";
  {
    std::ofstream stream(file);
    stream << "preserve";
  }
  EXPECT_THROW(create_automatic_build_directory(file), raft::logic_error);
  EXPECT_THROW(create_automatic_build_directory({}), raft::logic_error);
  std::ifstream stream(file);
  std::string contents;
  stream >> contents;
  EXPECT_EQ(contents, "preserve");
}

TEST(HnswExternalWorkspace, PreservesCallerFilesAndPublishesAtomically)
{
  temporary_directory directory;
  auto sentinel = directory.path() / "sentinel.txt";
  {
    std::ofstream stream(sentinel);
    stream << "caller-owned";
  }

  std::filesystem::path failed_workspace;
  {
    external_workspace workspace(directory.path(), 17);
    failed_workspace = workspace.invocation_dir();
    EXPECT_TRUE(std::filesystem::is_empty(failed_workspace));
    auto stage    = workspace.create_private_file("owned.stage");
    uint8_t value = 7;
    pwrite_all(stage.get(), &value, 1, 0);
  }
  EXPECT_TRUE(std::filesystem::exists(sentinel));
  EXPECT_FALSE(std::filesystem::exists(failed_workspace));

  {
    external_workspace workspace(directory.path(), 18);
    auto partial   = workspace.create_partial(4);
    uint32_t value = 42;
    pwrite_all(partial.get(), &value, sizeof(value), 0);
    workspace.publish(partial);
  }
  EXPECT_TRUE(std::filesystem::exists(directory.path() / "hnsw_index.bin"));
  EXPECT_TRUE(std::filesystem::exists(sentinel));
  EXPECT_THROW(external_workspace(directory.path(), 19), raft::logic_error);
}

TEST(HnswExternalWorkspace, ConcurrentPublishHasOneWinner)
{
  temporary_directory directory;
  std::ofstream(directory.path() / "sentinel") << "caller";
  {
    external_workspace first(directory.path(), 1);
    external_workspace second(directory.path(), 2);
    auto winner = first.create_partial(3);
    auto loser  = second.create_partial(3);
    pwrite_all(winner.get(), "one", 3, 0);
    pwrite_all(loser.get(), "two", 3, 0);
    first.publish(winner);
    EXPECT_THROW(second.publish(loser), raft::logic_error);
    EXPECT_TRUE(first.published());
    EXPECT_FALSE(second.published());
  }
  std::string bytes;
  std::ifstream(directory.path() / "hnsw_index.bin") >> bytes;
  EXPECT_EQ(bytes, "one");
  std::ifstream(directory.path() / "sentinel") >> bytes;
  EXPECT_EQ(bytes, "caller");
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory.path()),
                          std::filesystem::directory_iterator{}),
            2);
}

TEST(HnswExternalWorkspace, PreparationFailureLeavesNoIndex)
{
  temporary_directory directory;
  {
    external_workspace workspace(directory.path(), 1);
    auto output = workspace.create_partial(4);
    EXPECT_THROW(workspace.prepare_reader(cuvs::util::file_descriptor{}), raft::logic_error);
    EXPECT_FALSE(std::filesystem::exists(workspace.final_path()));
  }
  external_workspace retry(directory.path(), 2);
  auto output = retry.create_partial(4);
  auto reader = retry.prepare_reader(output);
  retry.publish(output);
  EXPECT_TRUE(reader.is_valid());
  EXPECT_TRUE(std::filesystem::exists(retry.final_path()));
}

TEST(HnswExternalWorkspace, SyncFailureReportsPublishedIndex)
{
  temporary_directory directory;
  std::ofstream(directory.path() / "sentinel") << "caller";
  {
    external_workspace workspace(directory.path(), 1);
    auto output = workspace.create_partial(4);
    pwrite_all(output.get(), "done", 4, 0);
    try {
      workspace.publish(output, [](int) {
        errno = EIO;
        return -1;
      });
      FAIL() << "Directory sync failure was ignored";
    } catch (const raft::logic_error& error) {
      std::string message(error.what());
      EXPECT_NE(message.find("index published"), std::string::npos);
      EXPECT_NE(message.find(workspace.final_path().string()), std::string::npos);
      EXPECT_NE(message.find("durability unconfirmed"), std::string::npos);
      EXPECT_NE(message.find(strerror(EIO)), std::string::npos);
      EXPECT_TRUE(workspace.published());
    }
  }
  std::string bytes;
  std::ifstream(directory.path() / "hnsw_index.bin") >> bytes;
  EXPECT_EQ(bytes, "done");
  std::ifstream(directory.path() / "sentinel") >> bytes;
  EXPECT_EQ(bytes, "caller");
  EXPECT_EQ(std::distance(std::filesystem::directory_iterator(directory.path()),
                          std::filesystem::directory_iterator{}),
            2);
  EXPECT_THROW(external_workspace(directory.path(), 2), raft::logic_error);
}

TEST(HnswExternalHierarchy, DeterministicNestedDistribution)
{
  constexpr uint32_t rows = 1'000'000;
  uint64_t level_one      = 0;
  uint64_t level_two      = 0;
  for (uint32_t id = 0; id < rows; ++id) {
    auto first  = level_for_internal_id(id, hnsw_level_seed, 24);
    auto second = level_for_internal_id(id, hnsw_level_seed, 24);
    EXPECT_EQ(first, second);
    level_one += first >= 1;
    level_two += first >= 2;
  }
  EXPECT_NEAR(static_cast<double>(level_one) / rows, 1.0 / 24.0, 0.001);
  EXPECT_NEAR(static_cast<double>(level_two) / rows, 1.0 / (24.0 * 24.0), 0.0002);
  EXPECT_LE(level_two, level_one);
  auto summary = summarize_hierarchy(rows, 24);
  ASSERT_FALSE(summary.active_by_level.empty());
  EXPECT_EQ(summary.active_by_level[0], level_one);
}

TEST(HnswExternalLayout, VariableDegreePreservesRowLayout)
{
  hnsw_serialize_layout layout;
  layout.graph_degree = 3;
  layout.maxM0        = 4;
  layout.dimension    = 2;
  std::array<float, 2> vector{1.5f, -2.0f};
  for (uint32_t degree = 0; degree <= layout.graph_degree; ++degree) {
    std::array<uint32_t, 3> neighbors{7, 8, 9};
    std::fill(neighbors.begin() + degree,
              neighbors.end(),
              cuvs::neighbors::cagra::kInvalidNeighbor<uint32_t>);
    std::ostringstream writer;
    write_hnsw_base_row(writer, layout, neighbors.data(), vector.data(), 42);
    auto bytes = writer.str();
    ASSERT_EQ(bytes.size(), 5 * sizeof(uint32_t) + sizeof(vector) + sizeof(size_t));
    uint32_t count;
    std::memcpy(&count, bytes.data(), sizeof(count));
    EXPECT_EQ(count, degree);
    EXPECT_EQ(std::memcmp(bytes.data() + sizeof(count), neighbors.data(), sizeof(neighbors)), 0);
    uint32_t padding;
    std::memcpy(&padding, bytes.data() + 4 * sizeof(uint32_t), sizeof(padding));
    EXPECT_EQ(padding, 0);
    EXPECT_EQ(std::memcmp(bytes.data() + 5 * sizeof(uint32_t), vector.data(), sizeof(vector)), 0);
    size_t label;
    std::memcpy(&label, bytes.data() + bytes.size() - sizeof(label), sizeof(label));
    EXPECT_EQ(label, 42);
  }
}

TEST(HnswExternalLayout, UpperLinksUseHnswlibIdsAndZeroPadding)
{
  hnsw_serialize_layout layout;
  layout.M = 3;
  std::array<hnswlib::tableint, 2> neighbors{7, 9};
  std::ostringstream writer;
  write_hnsw_upper_block(writer, layout, neighbors.data(), neighbors.size());
  const auto bytes = writer.str();
  hnswlib::linklistsizeint count;
  std::array<hnswlib::tableint, 3> links;
  ASSERT_EQ(bytes.size(), sizeof(count) + sizeof(links));
  std::memcpy(&count, bytes.data(), sizeof(count));
  std::memcpy(links.data(), bytes.data() + sizeof(count), sizeof(links));
  EXPECT_EQ(count, neighbors.size());
  EXPECT_EQ(links, (std::array<hnswlib::tableint, 3>{7, 9, 0}));
}

TEST(HnswExternalLayout, WritesLoadableNoneHierarchy)
{
  temporary_directory directory;
  auto path         = directory.path() / "tiny.bin";
  auto batched_path = directory.path() / "tiny-batched.bin";
  cuvs::util::file_descriptor fd(path.string(), O_CREAT | O_EXCL | O_RDWR, 0600);
  hnswlib::L2Space<float, float> space(2);
  hierarchy_summary summary;
  auto layout = make_hnsw_serialize_layout<float>(&space, 4, 2, 2, 100, false, summary);
  auto exact  = layout.exact_file_size(0);
  ASSERT_EQ(::posix_fallocate(fd.get(), 0, static_cast<off_t>(exact)), 0);
  sequential_file_writer writer(fd, 0, 8);
  write_hnsw_header(writer, layout);
  std::array<std::array<float, 2>, 4> vectors{{{0, 0}, {1, 0}, {0, 1}, {1, 1}}};
  std::array<std::array<uint32_t, 2>, 4> neighbors{{{1, 2}, {0, 3}, {0, 3}, {1, 2}}};
  for (uint32_t row = 0; row < 4; ++row) {
    write_hnsw_base_row(writer, layout, neighbors[row].data(), vectors[row].data(), row);
  }
  for (uint32_t row = 0; row < 4; ++row) {
    write_hnsw_upper_node_header(writer, layout, 0);
  }
  writer.flush();
  EXPECT_EQ(writer.position(), exact);
  EXPECT_GT(writer.request_count(), 1);
  fd.close();

  raft::resources res;
  index_params params;
  params.hierarchy       = HnswHierarchy::NONE;
  params.ef_construction = 100;
  {
    std::ofstream batched(batched_path, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(batched);
    serialize_to_hnswlib_batched<float, uint32_t>(
      res,
      batched,
      params,
      vectors.size(),
      vectors[0].size(),
      neighbors[0].size(),
      cuvs::distance::DistanceType::L2Expanded,
      [&](int64_t start, int64_t count, auto graph_batch, auto dataset_batch, auto label_batch) {
        for (int64_t row = 0; row < count; ++row) {
          for (int64_t edge = 0; edge < static_cast<int64_t>(neighbors[0].size()); ++edge) {
            graph_batch(row, edge) = neighbors[start + row][edge];
          }
          for (int64_t column = 0; column < static_cast<int64_t>(vectors[0].size()); ++column) {
            dataset_batch(row, column) = vectors[start + row][column];
          }
          label_batch(row) = static_cast<uint32_t>(start + row);
        }
      });
  }
  std::ifstream shared_bytes(path, std::ios::binary);
  std::ifstream batched_bytes(batched_path, std::ios::binary);
  ASSERT_TRUE(shared_bytes && batched_bytes);
  std::vector<char> shared_contents((std::istreambuf_iterator<char>(shared_bytes)),
                                    std::istreambuf_iterator<char>());
  std::vector<char> batched_contents((std::istreambuf_iterator<char>(batched_bytes)),
                                     std::istreambuf_iterator<char>());
  EXPECT_EQ(shared_contents, batched_contents);

  EXPECT_NO_THROW({
    hnswlib::HierarchicalNSW<float> loaded(&space, path.string());
    EXPECT_EQ(loaded.getCurrentElementCount(), 4);
  });
  EXPECT_NO_THROW({
    hnswlib::HierarchicalNSW<float> loaded(&space, batched_path.string());
    EXPECT_EQ(loaded.getCurrentElementCount(), 4);
  });
}

}  // namespace
}  // namespace cuvs::neighbors::hnsw::detail::external
