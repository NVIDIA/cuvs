/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "cuvs_test_device_ops.hpp"

#include <cuvs/distance/distance.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/kvp.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng_state.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::test_helpers {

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

template <typename T>
void normal(raft::resources const& handle,
            raft::random::RngState& rng,
            T* out,
            std::size_t len,
            T mean,
            T stddev);

template <typename T, typename IdxT>
void make_blobs(raft::resources const& handle,
                T* out,
                IdxT* labels,
                IdxT n_rows,
                IdxT n_cols,
                IdxT n_clusters,
                T cluster_std,
                bool shuffle,
                T center_box_min,
                T center_box_max,
                std::uint64_t seed);

template <typename T, typename IdxT>
void make_blobs(raft::resources const& handle,
                T* out,
                IdxT* labels,
                IdxT n_rows,
                IdxT n_cols,
                IdxT n_clusters,
                T cluster_std,
                bool shuffle,
                T center_box_min,
                T center_box_max,
                std::uint64_t seed,
                bool row_major,
                const T* centers = nullptr);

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

template <typename EvalT, typename DataT, typename IdxT>
void naive_neighbor_distance(raft::resources const& handle,
                             EvalT* dist,
                             const DataT* x,
                             const DataT* queries,
                             const IdxT* neighbors,
                             std::size_t n_queries,
                             uint32_t k,
                             std::size_t n_cols,
                             cuvs::distance::DistanceType metric);

void sample_rows(raft::resources const& handle,
                 raft::random::RngState rng,
                 raft::device_matrix_view<const float, int64_t> input,
                 raft::device_matrix_view<float, int64_t> output);

template <typename IdxT>
IdxT rmat_generate_bitmap(raft::resources const& handle,
                          IdxT m,
                          IdxT n,
                          float sparsity,
                          uint32_t* bitmap,
                          std::size_t bitmap_words);

template <typename IdxT, typename AccT>
void extract_kvp_values(AccT* out,
                        const raft::KeyValuePair<IdxT, AccT>* in,
                        std::size_t len,
                        cudaStream_t stream);

}  // namespace cuvs::test_helpers
