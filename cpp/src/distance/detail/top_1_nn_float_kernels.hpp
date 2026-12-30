/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../top_1_nn.cuh"

#include <raft/core/kvp.hpp>
#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>

namespace cuvs::distance::detail {

void launch_top_1_nn_cagra_epilog(raft::resources const& handle,
                                  const uint32_t* neighbors,
                                  float* dist,
                                  void* nearest_idx,
                                  int64_t m,
                                  bool idx_is_i64,
                                  bool sqrt);

void launch_top_1_nn_float_refine(raft::resources const& handle,
                                  const float* x,
                                  const float* y,
                                  const void* nearest,
                                  void* distance,
                                  int64_t m,
                                  int64_t k,
                                  bool sqrt,
                                  uint8_t nearest_kind,
                                  uint8_t out_kind);

template <typename IdxT, typename OutPtrT>
void launch_top_1_nn_float_legacy_fused(raft::resources const& handle,
                                        OutPtrT output,
                                        const float* x,
                                        const float* y,
                                        const float* xn,
                                        const float* yn,
                                        IdxT m,
                                        IdxT n,
                                        IdxT k,
                                        void* workspace,
                                        bool sqrt,
                                        bool init_out_buffer,
                                        bool is_row_major,
                                        DistanceType metric,
                                        float metric_arg);

template <typename IdxT, typename OutPtrT>
void launch_top_1_nn_float_unfused(raft::resources const& handle,
                                   OutPtrT output,
                                   const float* x,
                                   const float* y,
                                   const float* xn,
                                   const float* yn,
                                   IdxT m,
                                   IdxT n,
                                   IdxT k,
                                   const Top1nnTuning& tuning,
                                   void* workspace,
                                   std::size_t workspace_bytes,
                                   bool sqrt,
                                   bool init_out_buffer,
                                   bool is_row_major,
                                   DistanceType metric,
                                   float metric_arg,
                                   bool strict_fp32);

}  // namespace cuvs::distance::detail
