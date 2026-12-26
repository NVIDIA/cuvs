/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>

#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::c_test_helpers {

template <typename T>
void uniform(raft::resources const& handle,
             raft::random::RngState& rng,
             T* out,
             std::size_t len,
             T min_val,
             T max_val);

template <typename T>
void uniform_int(raft::resources const& handle,
                 raft::random::RngState& rng,
                 T* out,
                 std::size_t len,
                 T min_val,
                 T max_val);

void make_blobs_f32_i32(float* out,
                        int32_t* labels,
                        int32_t n_rows,
                        int32_t n_cols,
                        int32_t n_clusters,
                        cudaStream_t stream,
                        bool row_major,
                        float cluster_std,
                        bool shuffle,
                        float center_box_min,
                        float center_box_max,
                        std::uint64_t seed,
                        raft::random::GeneratorType type);

template <typename EvalT, typename DataT, typename IdxT>
void naive_knn(raft::resources const& handle,
               EvalT* dist_topk,
               IdxT* indices_topk,
               const DataT* x,
               const DataT* y,
               std::size_t n_inputs,
               std::size_t input_len,
               std::size_t dim,
               uint32_t k,
               cuvs::distance::DistanceType type);

}  // namespace cuvs::c_test_helpers
