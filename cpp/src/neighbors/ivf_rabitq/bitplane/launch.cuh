/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "scan_planner.hpp"
#include "search_kernels.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/resources.hpp>

#include <cstdint>

/*
 * The row-type independent kernels of the bit-plane range search are compiled once
 * (bitplane_scan.cu); the row-type dependent pipeline (the exact level) is instantiated per type.
 */
namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/**
 * Compute capability (capped below 80 when the tensor-core scan is not compiled for the device)
 * and opt-in shared memory of the current device (cached per device).
 */
auto current_scan_device() -> scan_device;

/** The scan kernel for a batch on the current device (see plan_scan_kernel in scan_planner.hpp). */
auto choose_scan(const range_search_params& params, int64_t n_queries, uint32_t padded_dim)
  -> scan_choice;

/** Launch the level-0 scan (of `level0_bits`-bit codes) over the plan's device-side units. */
void launch_scan(raft::resources const& res,
                 const scan_args& args,
                 const scan_choice& choice,
                 uint32_t level0_bits);

/** Launch one refine level over the device-side count of its input pairs. */
void launch_refine(raft::resources const& res, const refine_args& args);

/** eps0 of a per-level failure probability at a code dimensionality (cached). */
auto cached_error_multiplier(double probability, int64_t padded_dim) -> double;

/** Number of SMs of the current device (cached per device). */
auto sm_count() -> int;

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
