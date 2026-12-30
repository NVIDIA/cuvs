/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/resources.hpp>

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::all_neighbors::detail {

void launch_merge_subgraphs(cudaStream_t stream,
                            size_t k,
                            size_t num_data_in_cluster,
                            int64_t* inverted_indices_d,
                            float* global_distances,
                            float* batch_distances_d,
                            int64_t* global_neighbors,
                            int64_t* batch_neighbors_d,
                            bool select_min,
                            bool sweep_all);

void shift_indices(raft::resources const& res, int64_t* indices, int64_t rows, int64_t cols);

void shift_distances(raft::resources const& res,
                     float* distances,
                     int64_t rows,
                     int64_t cols,
                     const float* col0,
                     float fill);

template <typename T>
void fill(T* dst, size_t n, T val, cudaStream_t stream);

void core_distances(const float* distances, size_t k, size_t rows, float* out, cudaStream_t stream);

void apply_reachability(float* dots,
                        const float* norms,
                        const float* core,
                        size_t i,
                        size_t j,
                        size_t rows,
                        size_t cols,
                        float alpha,
                        bool cosine,
                        bool take_sqrt,
                        cudaStream_t stream);

}  // namespace cuvs::neighbors::all_neighbors::detail
