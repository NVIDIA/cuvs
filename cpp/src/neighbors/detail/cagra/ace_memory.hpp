/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/util/host_memory.hpp>

#include <raft/core/error.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/cuda_device.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <optional>
#include <string>
#include <tuple>

namespace cuvs::neighbors::cagra::detail {

constexpr double to_gib(size_t bytes) { return static_cast<double>(bytes) / (1 << 30); }

// Memory requirements for ACE operation
struct ace_memory_requirements {
  size_t partition_labels_size;
  size_t id_mapping_size;
  size_t sub_dataset_size;
  size_t sub_graph_size;
  size_t cagra_graph_size;
  size_t total_size;
  size_t available_host_memory;
  size_t available_gpu_memory;
};

// Amount of host memory that can be used for the build
constexpr double usable_cpu_memory_fraction = 0.8;

// Factor to account for imbalances in the partitions (maximum allowed is 3x the average)
constexpr double imbalance_factor = 3.0;

// Current partitioning adds each vector into 2 partitions (core and augmented)
constexpr double vector_expansion_factor = 2.0;

// Use a configured GiB cap when it fits in the measured memory. Otherwise keep the measured value.
inline size_t ace_resolve_available_memory(size_t actual_bytes,
                                           std::optional<double> configured_gb,
                                           const char* memory_kind)
{
  if (!configured_gb.has_value() || *configured_gb <= 0) { return actual_bytes; }

  const auto configured_bytes = static_cast<size_t>(*configured_gb * (1ULL << 30));
  if (actual_bytes < configured_bytes) {
    RAFT_LOG_WARN(
      "ACE: Actual %s memory (%.2f GiB) is less than configured limit (%.2f GiB). "
      "Using actual %s memory.",
      memory_kind,
      to_gib(actual_bytes),
      to_gib(configured_bytes),
      memory_kind);
    return actual_bytes;
  }

  RAFT_LOG_INFO("ACE: Using overridden %s memory limit: %.2f GiB", memory_kind, *configured_gb);
  return configured_bytes;
}

// Raise the partition count so the scaling portion of the estimate fits in available_bytes.
inline size_t ace_suggest_partition_count(size_t n_partitions,
                                          size_t dynamic_bytes,
                                          double available_bytes)
{
  const auto suggested =
    static_cast<size_t>(std::ceil(dynamic_bytes * n_partitions / available_bytes));
  return std::max(suggested, n_partitions + 1);
}

// Check if disk mode should be used for ACE based on memory constraints
template <typename T, typename IdxT>
bool ace_check_use_disk_mode(raft::resources const& res,
                             bool use_disk,
                             const std::string& build_dir,
                             size_t dataset_size,
                             size_t dataset_dim,
                             size_t n_partitions,
                             size_t intermediate_degree,
                             size_t graph_degree,
                             std::optional<double> max_host_memory_gb,
                             std::optional<double> max_gpu_memory_gb,
                             bool guarantee_connectivity,
                             ace_memory_requirements& mem)
{
  const auto host_memory = cuvs::util::get_host_memory_info();
  RAFT_EXPECTS(host_memory.available > 0,
               "ACE: No host memory is available within the current system or cgroup limit");
  if (host_memory.cgroup_limit.has_value() && host_memory.cgroup_current.has_value() &&
      host_memory.cgroup_reclaimable_file.has_value() &&
      host_memory.cgroup_working_set.has_value()) {
    const size_t cgroup_headroom = *host_memory.cgroup_working_set < *host_memory.cgroup_limit
                                     ? *host_memory.cgroup_limit - *host_memory.cgroup_working_set
                                     : 0;
    RAFT_LOG_INFO(
      "ACE: Cgroup host memory limit: %.2f GiB, current: %.2f GiB, reclaimable file cache: %.2f "
      "GiB, working set: %.2f GiB, headroom: %.2f GiB; system available: %.2f GiB, effective "
      "available: %.2f GiB",
      to_gib(*host_memory.cgroup_limit),
      to_gib(*host_memory.cgroup_current),
      to_gib(*host_memory.cgroup_reclaimable_file),
      to_gib(*host_memory.cgroup_working_set),
      to_gib(cgroup_headroom),
      to_gib(host_memory.system_available),
      to_gib(host_memory.available));
  }

  mem.available_host_memory =
    ace_resolve_available_memory(host_memory.available, max_host_memory_gb, "host");
  size_t sub_partition_size =
    static_cast<size_t>(imbalance_factor * vector_expansion_factor *
                        raft::div_rounding_up_safe(dataset_size, n_partitions));
  const auto workspace_sizes = helpers::optimize_workspace_size(
    sub_partition_size, graph_degree, intermediate_degree, sizeof(IdxT), guarantee_connectivity);
  const auto opt_host_ws_total = std::get<0>(workspace_sizes);
  const auto opt_dev_ws_total  = std::get<1>(workspace_sizes);

  // Optimistic memory model: focus on largest arrays, assumes all partitions are of equal size
  // For memory path:
  //   - Partition labels (core + augmented): vector_expansion_factor * dataset_size * sizeof(IdxT)
  //   - Backward ID mapping arrays (core + augmented): vector_expansion_factor * dataset_size *
  //   sizeof(IdxT)
  //   - Avg. per-partition dataset: vector_expansion_factor * (dataset_size / n_partitions) *
  //   dataset_dim * sizeof(T)
  //   - Avg. per-partition graph during build: vector_expansion_factor * (dataset_size /
  //   n_partitions) * (intermediate + final) * sizeof(IdxT)
  //   - Final assembled graph: dataset_size * graph_degree * sizeof(IdxT)
  mem.partition_labels_size = vector_expansion_factor * dataset_size * sizeof(IdxT);
  mem.id_mapping_size       = vector_expansion_factor * dataset_size * sizeof(IdxT);
  mem.sub_dataset_size      = sub_partition_size * dataset_dim * sizeof(T);
  mem.sub_graph_size   = sub_partition_size * (intermediate_degree + graph_degree) * sizeof(IdxT);
  mem.cagra_graph_size = dataset_size * graph_degree * sizeof(IdxT);
  mem.total_size       = mem.partition_labels_size + mem.id_mapping_size + mem.sub_dataset_size +
                   mem.sub_graph_size + mem.cagra_graph_size + opt_host_ws_total;

  RAFT_LOG_INFO("ACE build: host memory estimate required=%.2f GiB available=%.2f GiB",
                to_gib(mem.total_size),
                to_gib(mem.available_host_memory));

  bool host_memory_limited =
    static_cast<size_t>(usable_cpu_memory_fraction * mem.available_host_memory) < mem.total_size;

  // GPU is mostly limited by the index size (update_graph() in the end of this routine).
  // Check if GPU has enough memory for the final graph or use disk mode instead.
  // TODO: Extend model or use managed memory if running out of GPU memory.
  mem.available_gpu_memory =
    ace_resolve_available_memory(rmm::available_device_memory().second, max_gpu_memory_gb, "GPU");

  // what we need is maximum of:
  // * IVF-PQ on partition  (sub_dataset_size, uncompressed upper bound)
  // * optimize workspace (opt_dev_ws_total)
  // + some extra workspace (IVF-PQ search, ...)
  size_t extra_gpu_workspace_size = raft::resource::get_workspace_total_bytes(res);
  size_t gpu_memory_required =
    std::max(mem.sub_dataset_size, opt_dev_ws_total) + extra_gpu_workspace_size;

  bool gpu_memory_limited = mem.available_gpu_memory < gpu_memory_required;

  RAFT_LOG_INFO("ACE: Estimated GPU memory required: %.2f GiB, available: %.2f GiB",
                to_gib(gpu_memory_required),
                to_gib(mem.available_gpu_memory));

  bool use_disk_mode = use_disk || host_memory_limited || gpu_memory_limited;
  if (use_disk_mode) { RAFT_EXPECTS(!build_dir.empty(), "ACE build directory must not be empty"); }

  if (host_memory_limited && gpu_memory_limited) {
    RAFT_LOG_INFO("ACE build: graph does not fit in host or GPU memory; using disk mode at %s",
                  build_dir.c_str());
  } else if (host_memory_limited) {
    RAFT_LOG_INFO("ACE build: graph does not fit in host memory; using disk mode at %s",
                  build_dir.c_str());
  } else if (gpu_memory_limited) {
    RAFT_LOG_INFO("ACE build: graph does not fit in GPU memory; using disk mode at %s",
                  build_dir.c_str());
  } else if (use_disk) {
    RAFT_LOG_INFO("ACE build: graph fits in host and GPU memory but disk mode is forced; using %s",
                  build_dir.c_str());
  } else {
    RAFT_LOG_INFO("ACE build: graph fits in host and GPU memory; using in-memory mode");
  }

  return use_disk_mode;
}

// Resolve the ACE partition count while preserving 0 as the auto-selection sentinel.
inline size_t ace_resolve_partition_count(size_t n_partitions)
{
  if (n_partitions == 0) { return 2; }
  if (n_partitions == 1) {
    RAFT_LOG_WARN(
      "ACE: Requested 1 partition; adjusted to 2 before applying partitioning heuristics");
    return 2;
  }
  return n_partitions;
}

// Validate the structural ACE partition-count invariants required by the labeler.
inline void ace_validate_partition_count(size_t n_partitions,
                                         size_t dataset_size,
                                         bool adjusted_for_memory = false)
{
  RAFT_EXPECTS(n_partitions <= dataset_size,
               adjusted_for_memory
                 ? "ACE: configured memory limit is unsatisfiable because the requested partition "
                   "count cannot exceed dataset size"
                 : "ACE: number of partitions cannot exceed dataset size");
}

inline size_t ace_initial_partition_count(size_t npartitions, size_t dataset_size)
{
  size_t n_partitions = ace_resolve_partition_count(npartitions);

  ace_validate_partition_count(n_partitions, dataset_size);

  size_t min_required_per_partition = 1000;
  if (n_partitions > dataset_size / min_required_per_partition) {
    n_partitions = dataset_size / min_required_per_partition;
    if (n_partitions < 2) {
      RAFT_LOG_WARN(
        "ACE build: reduced partitions to the minimum of 2 to avoid tiny partitions; regular "
        "CAGRA may be simpler");
      n_partitions = 2;
    } else {
      RAFT_LOG_WARN("ACE build: reduced partitions to %zu to avoid tiny partitions", n_partitions);
    }
  }

  return n_partitions;
}

}  // namespace cuvs::neighbors::cagra::detail
