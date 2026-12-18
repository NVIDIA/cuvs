/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/error.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace cuvs::neighbors::cagra::detail {

inline uint64_t external_checked_add(uint64_t lhs, uint64_t rhs, const char* what)
{
  RAFT_EXPECTS(rhs <= std::numeric_limits<uint64_t>::max() - lhs, "overflow computing %s", what);
  return lhs + rhs;
}

inline uint64_t external_checked_mul(uint64_t lhs, uint64_t rhs, const char* what)
{
  RAFT_EXPECTS(
    lhs == 0 || rhs <= std::numeric_limits<uint64_t>::max() / lhs, "overflow computing %s", what);
  return lhs * rhs;
}

inline uint64_t external_div_rounding_up(uint64_t value, uint64_t divisor)
{
  RAFT_EXPECTS(divisor != 0, "division by zero in external HNSW plan");
  return value / divisor + static_cast<uint64_t>(value % divisor != 0);
}

inline uint64_t external_maximum_partitions(uint64_t rows, uint64_t intermediate_degree)
{
  RAFT_EXPECTS(rows > intermediate_degree,
               "external HNSW dataset is too small for one valid CAGRA partition");
  constexpr uint64_t minimum_core_rows = 1000;
  uint64_t graph_limit =
    external_checked_mul(2, rows, "maximum external partition rows") /
    external_checked_add(intermediate_degree, 1, "minimum external partition occurrence count");
  uint64_t core_limit = rows / minimum_core_rows;
  return std::max<uint64_t>(2, std::min({rows, graph_limit, core_limit}));
}

struct external_row_range {
  uint64_t start = 0;
  uint64_t count = 0;
};

inline std::vector<external_row_range> make_external_sample_ranges(uint64_t rows,
                                                                   uint64_t sample_rows,
                                                                   uint64_t max_stripes = 16)
{
  RAFT_EXPECTS(sample_rows > 0 && sample_rows <= rows && max_stripes > 0,
               "invalid external HNSW sample range request");
  uint64_t stripe_count = std::min(max_stripes, sample_rows);
  if (stripe_count == 1) { return {{(rows - sample_rows) / 2, sample_rows}}; }
  uint64_t gap_count = stripe_count - 1;
  uint64_t gap_rows  = rows - sample_rows;
  std::vector<external_row_range> ranges;
  ranges.reserve(static_cast<size_t>(stripe_count));
  uint64_t cursor = 0;
  for (uint64_t stripe = 0; stripe < stripe_count; ++stripe) {
    uint64_t count =
      sample_rows / stripe_count + static_cast<uint64_t>(stripe < sample_rows % stripe_count);
    ranges.push_back({cursor, count});
    cursor = external_checked_add(cursor, count, "external sample range");
    if (stripe + 1 < stripe_count) {
      uint64_t gap = gap_rows / gap_count + static_cast<uint64_t>(stripe < gap_rows % gap_count);
      cursor       = external_checked_add(cursor, gap, "external sample gap");
    }
  }
  RAFT_EXPECTS(cursor == rows, "external HNSW sample ranges do not cover the requested span");
  return ranges;
}

struct ace_external_plan_input {
  uint64_t stage_file_bytes       = 1024;  // Overridden with concrete file and path sizes by HNSW.
  uint64_t rows                   = 0;
  uint64_t dim                    = 0;
  uint64_t element_size           = 0;
  uint64_t index_size             = sizeof(uint32_t);
  uint64_t M                      = 0;
  uint64_t intermediate_degree    = 0;
  uint64_t graph_degree           = 0;
  uint64_t requested_partitions   = 0;
  uint64_t available_host_bytes   = 0;
  uint64_t available_device_bytes = 0;
  bool guarantee_connectivity     = false;
  bool force_disk                 = false;
  bool hierarchy                  = true;
  uint32_t requested_queue_depth  = 2;
};

struct ace_external_byte_ledger {
  uint64_t source_scan                = 0;
  uint64_t centroid_sample            = 0;
  uint64_t stage_write                = 0;
  uint64_t stage_read                 = 0;
  uint64_t base_output                = 0;
  uint64_t upper_sidecar_write        = 0;
  uint64_t upper_sidecar_read         = 0;
  uint64_t final_upper_output         = 0;
  uint64_t expected_upper_occurrences = 0;

  [[nodiscard]] uint64_t logical_total() const
  {
    uint64_t total = external_checked_add(source_scan, centroid_sample, "source and sample bytes");
    total          = external_checked_add(total, stage_write, "logical byte total");
    total          = external_checked_add(total, stage_read, "logical byte total");
    total          = external_checked_add(total, base_output, "logical byte total");
    total          = external_checked_add(total, upper_sidecar_write, "logical byte total");
    total          = external_checked_add(total, upper_sidecar_read, "logical byte total");
    return external_checked_add(total, final_upper_output, "logical byte total");
  }
};

struct ace_external_plan {
  bool use_disk                         = false;
  uint64_t partitions                   = 0;
  uint64_t target_occurrences           = 0;
  uint64_t max_occurrences              = 0;
  uint64_t assignment_chunk_rows        = 0;
  uint64_t centroid_sample_rows         = 0;
  uint64_t metadata_bytes               = 0;
  uint64_t level_writer_bytes           = 0;
  uint64_t level_reader_bytes           = 0;
  uint64_t staging_buffer_bytes         = 0;
  uint64_t preferred_buffer_bytes       = 0;
  uint64_t hnsw_output_buffer_bytes     = 0;
  uint64_t global_upper_level_max_rows  = 0;
  uint32_t queue_depth                  = 1;
  uint64_t host_budget_bytes            = 0;
  uint64_t device_budget_bytes          = 0;
  uint64_t host_peak_bytes              = 0;
  uint64_t device_peak_bytes            = 0;
  uint64_t centroid_host_peak_bytes     = 0;
  uint64_t centroid_device_peak_bytes   = 0;
  uint64_t assignment_host_peak_bytes   = 0;
  uint64_t assignment_device_peak_bytes = 0;
  uint64_t partition_host_peak_bytes    = 0;
  uint64_t partition_device_peak_bytes  = 0;
  uint64_t hierarchy_host_peak_bytes    = 0;
  uint64_t hierarchy_device_peak_bytes  = 0;
  uint64_t host_fixed_bytes             = 0;
  uint64_t device_fixed_bytes           = 0;
  uint64_t host_per_occurrence          = 0;
  uint64_t host_reader_per_occurrence   = 0;
  uint64_t device_per_occurrence        = 0;
  ace_external_byte_ledger bytes;
};

inline uint64_t external_metadata_bytes(uint64_t partitions, uint64_t levels, uint64_t file_bytes)
{
  const auto files = external_checked_mul(
    2, external_checked_add(partitions, levels, "stage and upper files"), "file count");
  const auto owners = external_checked_mul(
    partitions, sizeof(uint64_t) + sizeof(uint32_t), "owner counts and prefixes");
  return external_checked_add(external_checked_mul(files, file_bytes, "stage file metadata"),
                              external_checked_add(owners, sizeof(uint32_t), "prefix end"),
                              "external metadata");
}

inline uint64_t external_partition_host_bytes(const ace_external_plan& plan, uint64_t rows)
{
  return external_checked_add(
    external_checked_add(plan.metadata_bytes, plan.host_fixed_bytes, "partition fixed bytes"),
    external_checked_mul(rows, plan.host_per_occurrence, "partition host rows"),
    "partition host peak");
}

inline ace_external_byte_ledger make_external_byte_ledger(const ace_external_plan_input& in,
                                                          uint64_t centroid_sample_rows)
{
  const uint64_t vector_bytes  = external_checked_mul(in.dim, in.element_size, "vector byte size");
  const uint64_t dataset_bytes = external_checked_mul(in.rows, vector_bytes, "dataset byte size");
  const uint64_t sample_bytes =
    external_checked_mul(centroid_sample_rows, vector_bytes, "centroid sample bytes");
  const uint64_t stage_record_bytes =
    external_checked_add(vector_bytes, 2 * sizeof(uint32_t), "stage record byte size");
  const uint64_t stage_one_direction = external_checked_mul(
    external_checked_mul(in.rows, 2, "stage occurrence count"), stage_record_bytes, "stage bytes");
  const uint64_t base_row_bytes = external_checked_add(
    external_checked_add(
      sizeof(uint32_t),
      external_checked_mul(in.graph_degree, in.index_size, "base neighbor bytes"),
      "base links"),
    external_checked_add(vector_bytes, sizeof(size_t), "base vector and label"),
    "base row bytes");
  const uint64_t base_output =
    external_checked_mul(in.rows, base_row_bytes, "base HNSW output bytes");

  const uint64_t expected_upper_occurrences = in.hierarchy && in.M > 1 ? in.rows / (in.M - 1) : 0;
  const uint64_t sidecar_record_bytes =
    external_checked_add(sizeof(uint32_t),
                         external_checked_mul(in.M, in.index_size, "upper sidecar links"),
                         "upper sidecar record");
  const uint64_t sidecar_one_direction =
    external_checked_mul(expected_upper_occurrences, sidecar_record_bytes, "upper sidecar bytes");
  const uint64_t upper_node_headers =
    external_checked_mul(in.rows, sizeof(uint32_t), "upper node headers");
  const uint64_t upper_block_bytes = external_checked_add(
    sizeof(uint32_t), external_checked_mul(in.M, in.index_size, "upper links"), "upper block");
  const uint64_t upper_links =
    external_checked_mul(expected_upper_occurrences, upper_block_bytes, "upper output links");

  return {dataset_bytes,
          sample_bytes,
          stage_one_direction,
          stage_one_direction,
          base_output,
          sidecar_one_direction,
          sidecar_one_direction,
          external_checked_add(upper_node_headers, upper_links, "final upper output"),
          expected_upper_occurrences};
}

inline ace_external_plan make_ace_external_plan(const ace_external_plan_input& in)
{
  RAFT_EXPECTS(in.rows > 0 && in.dim > 0 && in.element_size > 0,
               "external HNSW plan requires a non-empty dataset");
  RAFT_EXPECTS(in.rows <= std::numeric_limits<uint32_t>::max(),
               "external HNSW build supports at most UINT32_MAX rows");
  RAFT_EXPECTS(in.requested_partitions <= in.rows,
               "ACE: number of partitions cannot exceed dataset size");
  RAFT_EXPECTS(in.dim <= std::numeric_limits<uint32_t>::max(),
               "external HNSW build supports at most UINT32_MAX dimensions");
  RAFT_EXPECTS(in.M >= 2 && in.graph_degree > 0 && in.intermediate_degree >= in.graph_degree,
               "invalid graph degrees in external HNSW plan");

  constexpr uint64_t one_mib = uint64_t{1} << 20;
  constexpr uint64_t one_gib = uint64_t{1} << 30;
  const uint64_t host_limit =
    in.available_host_bytes == 0 ? std::numeric_limits<uint64_t>::max() : in.available_host_bytes;
  const uint64_t device_limit  = in.available_device_bytes == 0
                                   ? std::numeric_limits<uint64_t>::max()
                                   : in.available_device_bytes;
  const uint64_t host_budget   = host_limit - host_limit / 5;
  const uint64_t device_budget = device_limit - device_limit / 5;
  const uint64_t vector_bytes  = external_checked_mul(in.dim, in.element_size, "vector byte size");

  constexpr uint64_t minimum_buffer    = uint64_t{64} << 10;
  const uint64_t minimum_output_buffer = std::max<uint64_t>(
    minimum_buffer,
    external_checked_mul(in.graph_degree, in.index_size, "minimum graph output buffer"));
  const uint64_t two_output_buffers =
    external_checked_mul(2, minimum_output_buffer, "minimum output buffers");
  const auto stage_record =
    external_checked_add(vector_bytes, 2 * sizeof(uint32_t), "stage record");
  const auto minimum_preferred_buffer = std::max(minimum_buffer, stage_record);
  // level_for_internal_id samples 53 bits. Bound the writer count without scanning the dataset.
  uint64_t levels = 0;
  if (in.hierarchy) {
    for (uint64_t threshold = (uint64_t{1} << 53) + 1; threshold >= in.M; threshold /= in.M) {
      ++levels;
    }
  }
  const auto link_record = external_checked_add(
    sizeof(uint32_t), external_checked_mul(in.M, in.index_size, "upper links"), "upper record");
  const auto minimum_writers = external_checked_mul(levels, 2 * 4096, "upper writer buffers");
  const auto minimum_readers =
    levels ? std::max(stage_record,
                      external_checked_mul(
                        levels, std::max<uint64_t>(4096, link_record), "upper reader buffers"))
           : 0;
  const auto minimum_io =
    external_checked_add(two_output_buffers, minimum_preferred_buffer, "output and stage reader");
  const auto minimum_host_headroom = std::max(
    2 * one_mib,
    external_checked_add(minimum_io,
                         external_checked_add(minimum_readers, minimum_writers, "upper buffers"),
                         "host buffers"));
  const auto minimum_device_headroom =
    external_checked_add(minimum_output_buffer, sizeof(uint32_t), "graph and error flag");
  RAFT_EXPECTS(host_budget >= minimum_host_headroom && device_budget >= minimum_device_headroom,
               "external HNSW memory cap is too small for bounded I/O buffers");

  ace_external_plan out;
  out.host_budget_bytes       = host_budget;
  out.device_budget_bytes     = device_budget;
  uint64_t maximum_partitions = external_maximum_partitions(in.rows, in.intermediate_degree);
  out.partitions              = std::max<uint64_t>(2, in.requested_partitions);
  out.partitions              = std::min(out.partitions, maximum_partitions);

  // Cap ACE's 1% centroid sample at 8 GiB and 25% of each memory budget.
  uint64_t sample_cap = 8 * one_gib;
  if (host_budget != std::numeric_limits<uint64_t>::max()) {
    sample_cap = std::min(sample_cap, host_budget / 4);
  }
  if (device_budget != std::numeric_limits<uint64_t>::max()) {
    sample_cap = std::min(sample_cap, device_budget / 4);
  }
  const uint64_t graph_row =
    external_checked_mul(in.graph_degree, in.index_size, "partition graph row");
  out.host_reader_per_occurrence = external_checked_add(
    vector_bytes,
    external_checked_mul(2, in.index_size, "reader mapping and core label row"),
    "host bytes per prefetched partition occurrence");
  const auto host_row = external_checked_add(
    out.host_reader_per_occurrence,
    external_checked_add(graph_row, in.hierarchy ? sizeof(uint8_t) : 0, "graph and level"),
    "resident partition row");
  const auto device_row = external_checked_add(
    external_checked_add(vector_bytes, in.index_size, "device vectors and mapping"),
    external_checked_mul(
      external_checked_add(in.intermediate_degree, in.graph_degree, "combined graph degree"),
      in.index_size,
      "device graph rows"),
    "device partition row");

  // A promoted row may retain a source ordinal, a vector, an ID and M neighbors.
  const auto promoted_row =
    levels ? external_checked_add(
               external_checked_add(vector_bytes, sizeof(uint64_t), "promoted vector and ordinal"),
               link_record,
               "promoted row")
           : 0;
  auto update_peaks = [&] {
    out.metadata_bytes = external_metadata_bytes(out.partitions, levels, in.stage_file_bytes);
    if (levels) {
      out.metadata_bytes = external_checked_add(
        out.metadata_bytes, std::max(stage_record, link_record), "upper record scratch");
    }
    RAFT_EXPECTS(out.metadata_bytes <= host_budget - minimum_host_headroom,
                 "external HNSW metadata requires %zu bytes, %zu available after minimum buffers",
                 static_cast<size_t>(out.metadata_bytes),
                 static_cast<size_t>(host_budget - minimum_host_headroom));
    uint64_t requested_sample = std::max<uint64_t>(
      external_checked_mul(100, out.partitions, "minimum centroid samples"), in.rows / 100);
    uint64_t sample_rows = std::min(requested_sample, in.rows);
    sample_rows = std::min(sample_rows, std::max<uint64_t>(1, sample_cap / sizeof(float) / in.dim));
    RAFT_EXPECTS(sample_rows >= out.partitions,
                 "host/device cap is too small for one centroid sample per partition");
    out.centroid_sample_rows = sample_rows;
    // Core plus spill with 3x imbalance. The optimizer's batch size depends on this candidate.
    out.target_occurrences = external_div_rounding_up(
      external_checked_mul(2, in.rows, "target partition occurrences"), out.partitions);
    out.max_occurrences = external_div_rounding_up(
      external_checked_mul(in.rows, 6, "skewed partition rows"), out.partitions);
    // Guard size_t arithmetic in the optimizer with an upper bound covering all
    // graph, batch and debug arrays, plus the optional quadratic MST scratch.
    RAFT_EXPECTS(in.index_size == sizeof(uint32_t), "external HNSW requires uint32_t indices");
    auto graph_bytes = external_checked_mul(
      out.max_occurrences,
      external_checked_mul(in.intermediate_degree, in.index_size, "optimizer row"),
      "optimizer graph");
    auto mst   = in.guarantee_connectivity
                   ? external_checked_mul(in.graph_degree, graph_row, "MST scratch")
                   : 0;
    auto bound = external_checked_add(
      external_checked_mul(16, graph_bytes, "optimizer arrays"), mst, "optimizer workspace");
    RAFT_EXPECTS(bound <= std::numeric_limits<size_t>::max(), "optimizer workspace exceeds size_t");
    const auto [host, device, host_fixed, device_fixed] =
      cagra::helpers::optimize_workspace_size(out.max_occurrences,
                                              in.graph_degree,
                                              in.intermediate_degree,
                                              in.index_size,
                                              in.guarantee_connectivity);
    RAFT_EXPECTS(host >= host_fixed && device >= device_fixed,
                 "invalid optimizer workspace estimate");
    out.host_fixed_bytes    = host_fixed;
    out.device_fixed_bytes  = device_fixed;
    out.host_per_occurrence = external_checked_add(
      external_checked_add(host_row, promoted_row, "partition and promoted rows"),
      external_div_rounding_up(host - host_fixed, out.max_occurrences),
      "host optimization row");
    out.device_per_occurrence =
      external_checked_add(device_row,
                           external_div_rounding_up(device - device_fixed, out.max_occurrences),
                           "device optimization row");
    out.host_peak_bytes   = external_partition_host_bytes(out, out.max_occurrences);
    out.device_peak_bytes = external_checked_add(
      out.device_fixed_bytes,
      external_checked_mul(
        out.max_occurrences, out.device_per_occurrence, "external device partition peak"),
      "external device peak");
  };
  update_peaks();

  // Reserve I/O storage while selecting partitions, including the translated graph on device.
  while ((out.host_peak_bytes > host_budget - minimum_host_headroom ||
          out.device_peak_bytes > device_budget - minimum_device_headroom) &&
         out.partitions < maximum_partitions) {
    uint64_t next =
      std::min<uint64_t>(maximum_partitions,
                         std::max(external_checked_add(out.partitions, 1, "next partition count"),
                                  external_checked_mul(out.partitions, 2, "next partition count")));
    out.partitions = next;
    update_peaks();
  }
  RAFT_EXPECTS(out.host_peak_bytes <= host_budget - minimum_host_headroom,
               "external HNSW host cap is below the minimum planned partition peak");
  RAFT_EXPECTS(out.device_peak_bytes <= device_budget - minimum_device_headroom,
               "external HNSW device cap is below the minimum planned partition peak");

  uint64_t host_headroom = host_budget - out.host_peak_bytes;
  RAFT_EXPECTS(host_headroom >= 2 * one_mib,
               "external HNSW host cap leaves less than 2 MiB for staging and output buffers");
  const uint64_t second_partition_host_bytes = external_checked_mul(
    out.max_occurrences, out.host_reader_per_occurrence, "prefetched partition host peak");
  out.queue_depth = 1;
  if (in.requested_queue_depth > 1 &&
      second_partition_host_bytes <= host_headroom - minimum_host_headroom) {
    out.queue_depth = 2;
    host_headroom -= second_partition_host_bytes;
  }
  const auto available_host = host_budget - out.metadata_bytes;
  out.staging_buffer_bytes =
    std::max(std::max(one_mib, stage_record), std::min(available_host / 4, 256 * one_mib));
  if (levels) {
    // All link and vector writers remain live while reading global vectors and sidecars.
    const auto extra       = std::min((host_headroom - minimum_host_headroom) / 8, 64 * one_mib);
    out.level_writer_bytes = external_checked_add(minimum_writers, extra, "upper writer capacity");
    out.level_reader_bytes = external_checked_add(minimum_readers, extra, "upper reader capacity");
    host_headroom -= out.level_writer_bytes + out.level_reader_bytes;
  }
  out.preferred_buffer_bytes = std::max(
    minimum_preferred_buffer,
    std::min<uint64_t>({host_headroom / 8, 64 * one_mib, host_headroom - two_output_buffers}));
  // A single stage reader can be live even at depth one, while loading the first partition.
  const auto concurrent_reader_buffer = out.preferred_buffer_bytes;
  out.hnsw_output_buffer_bytes =
    std::min<uint64_t>({(host_headroom - concurrent_reader_buffer) / 2,
                        64 * one_mib,
                        device_budget - out.device_peak_bytes - sizeof(uint32_t)});

  uint64_t centroid_bytes = external_checked_mul(
    out.partitions, external_checked_mul(in.dim, sizeof(float), "centroid row"), "centroid bytes");
  uint64_t assignment_host_row =
    external_checked_add(external_checked_mul(in.dim, sizeof(float), "assignment host input row"),
                         2 * sizeof(uint32_t),
                         "assignment host row");
  uint64_t assignment_device_row = external_checked_add(
    external_checked_mul(in.dim, sizeof(float), "assignment device input row"),
    external_checked_add(
      external_checked_mul(out.partitions, sizeof(float), "assignment distance row"),
      2 * sizeof(float) + 2 * sizeof(uint32_t),
      "assignment device output row"),
    "assignment device row");
  RAFT_EXPECTS(out.staging_buffer_bytes < available_host && centroid_bytes < device_budget,
               "external HNSW memory cap is too small for assignment buffers");
  uint64_t assignment_host_rows = (available_host - out.staging_buffer_bytes) / assignment_host_row;
  uint64_t assignment_device_rows = (device_budget - centroid_bytes) / assignment_device_row;
  out.assignment_chunk_rows =
    std::min<uint64_t>({uint64_t{32} * 1024, assignment_host_rows, assignment_device_rows});
  RAFT_EXPECTS(out.assignment_chunk_rows > 0,
               "external HNSW memory cap cannot hold one assignment row");

  uint64_t sample_float_bytes =
    external_checked_mul(out.centroid_sample_rows,
                         external_checked_mul(in.dim, sizeof(float), "centroid sample row"),
                         "centroid sample bytes");
  out.centroid_host_peak_bytes =
    external_checked_add(sample_float_bytes, out.metadata_bytes, "centroid host peak");
  out.centroid_device_peak_bytes =
    external_checked_add(sample_float_bytes, centroid_bytes, "centroid training device peak");
  out.assignment_host_peak_bytes = external_checked_add(
    external_checked_add(out.staging_buffer_bytes, out.metadata_bytes, "assignment state"),
    external_checked_mul(out.assignment_chunk_rows, assignment_host_row, "assignment host chunk"),
    "assignment host peak");
  out.assignment_device_peak_bytes = external_checked_add(
    centroid_bytes,
    external_checked_mul(
      out.assignment_chunk_rows, assignment_device_row, "assignment device chunk"),
    "assignment device peak");
  out.partition_host_peak_bytes = external_checked_add(
    out.host_peak_bytes,
    external_checked_add(
      out.queue_depth > 1 ? second_partition_host_bytes : 0,
      external_checked_add(
        external_checked_add(
          concurrent_reader_buffer, out.level_writer_bytes, "stage reader and level writers"),
        external_checked_mul(2, out.hnsw_output_buffer_bytes, "external output and graph buffers"),
        "external partition buffers"),
      "external queued partition buffers"),
    "external partition host peak");
  out.partition_device_peak_bytes = external_checked_add(
    out.device_peak_bytes,
    external_checked_add(out.hnsw_output_buffer_bytes, sizeof(uint32_t), "graph and error flag"),
    "external translated graph chunk");
  if (levels) {
    out.global_upper_level_max_rows = std::min({out.max_occurrences,
                                                host_budget / 4 / out.host_per_occurrence,
                                                device_budget / 4 / out.device_per_occurrence});
    out.hierarchy_host_peak_bytes   = external_checked_add(
      external_partition_host_bytes(out, out.global_upper_level_max_rows),
      external_checked_add(
        external_checked_add(out.level_writer_bytes, out.level_reader_bytes, "level buffers"),
        out.hnsw_output_buffer_bytes,
        "upper output"),
      "hierarchy host peak");
    out.hierarchy_device_peak_bytes = external_checked_mul(
      out.global_upper_level_max_rows, out.device_per_occurrence, "hierarchy device peak");
  }
  out.host_peak_bytes   = std::max({out.centroid_host_peak_bytes,
                                    out.assignment_host_peak_bytes,
                                    out.partition_host_peak_bytes,
                                    out.hierarchy_host_peak_bytes});
  out.device_peak_bytes = std::max({out.centroid_device_peak_bytes,
                                    out.assignment_device_peak_bytes,
                                    out.partition_device_peak_bytes,
                                    out.hierarchy_device_peak_bytes});
  RAFT_EXPECTS(out.host_peak_bytes <= host_budget && out.device_peak_bytes <= device_budget,
               "external HNSW phase buffers exceed the configured memory cap");

  out.bytes = make_external_byte_ledger(in, out.centroid_sample_rows);

  out.use_disk = in.force_disk;
  return out;
}

}  // namespace cuvs::neighbors::cagra::detail
