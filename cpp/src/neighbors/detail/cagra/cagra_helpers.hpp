/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

namespace cuvs::neighbors::cagra::helpers {

/** The batch size for the CAGRA optimize stage. */
constexpr static size_t kOptimizeBatchSize = 256 * 1024;

/** The query chunk size (search batch size) of the iterative CAGRA graph build. */
constexpr static size_t kIterativeBuildChunkSize = 8192;

/** Target upper bound on the total sample size. */
constexpr static size_t kBridgeMaxSample = size_t{1} << 17;

/**
 * Graph edges per bridging link: a sampled node gets max(1, graph_degree / kBridgeDegreePerLink)
 * links, capped at kMaxLinks; this is also the initial sampling ratio. Too many links weaken the
 * local neighborhoods of the CAGRA graph, too few reduce the connectivity between the components.
 */
constexpr static size_t kBridgeDegreePerLink = 4;

/** Device memory of one batch of candidate lists, so they never exist for all samples at once. */
constexpr static size_t kBridgeCandidateBatchBytes = size_t{256} << 20;

/** Upper bound of the device memory of bridging a disconnected graph after optimize. */
std::pair<size_t, size_t> bridge_workspace_size(size_t n_rows,
                                                size_t dim,
                                                size_t dtype_size,
                                                size_t graph_degree);

/** Upper bound of the host memory of bridging a disconnected graph after optimize. */
std::pair<size_t, size_t> bridge_host_workspace_size(size_t n_rows,
                                                     size_t dim,
                                                     size_t dtype_size,
                                                     size_t graph_degree);

/** Warns if bridging is not supported but WCC>1. */
void warn_bridging_unsupported(uint64_t num_components, const char* reason);

}  // namespace cuvs::neighbors::cagra::helpers
