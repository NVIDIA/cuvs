/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "c_test_helpers.hpp"

#include "neighbors/naive_knn.cuh"

#include <raft/random/make_blobs.cuh>
#include <raft/random/rng.cuh>

namespace cuvs::c_test_helpers {

template <typename T>
void uniform(raft::resources const& handle,
             raft::random::RngState& rng,
             T* out,
             std::size_t len,
             T min_val,
             T max_val)
{
  raft::random::uniform(handle, rng, out, len, min_val, max_val);
}

template <typename T>
void uniform_int(raft::resources const& handle,
                 raft::random::RngState& rng,
                 T* out,
                 std::size_t len,
                 T min_val,
                 T max_val)
{
  raft::random::uniformInt(handle, rng, out, len, min_val, max_val);
}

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
                        raft::random::GeneratorType type)
{
  raft::random::make_blobs<float, int32_t>(out,
                                           labels,
                                           n_rows,
                                           n_cols,
                                           n_clusters,
                                           stream,
                                           row_major,
                                           nullptr,
                                           nullptr,
                                           cluster_std,
                                           shuffle,
                                           center_box_min,
                                           center_box_max,
                                           seed,
                                           type);
}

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
               cuvs::distance::DistanceType type)
{
  cuvs::neighbors::naive_knn<EvalT, DataT, IdxT>(
    handle, dist_topk, indices_topk, x, y, n_inputs, input_len, dim, k, type);
}

template void uniform<float>(
  raft::resources const&, raft::random::RngState&, float*, std::size_t, float, float);
template void uniform<double>(
  raft::resources const&, raft::random::RngState&, double*, std::size_t, double, double);
template void uniform<half>(
  raft::resources const&, raft::random::RngState&, half*, std::size_t, half, half);

template void uniform_int<int8_t>(
  raft::resources const&, raft::random::RngState&, int8_t*, std::size_t, int8_t, int8_t);
template void uniform_int<uint8_t>(
  raft::resources const&, raft::random::RngState&, uint8_t*, std::size_t, uint8_t, uint8_t);
template void uniform_int<int>(
  raft::resources const&, raft::random::RngState&, int*, std::size_t, int, int);
template void uniform_int<int64_t>(
  raft::resources const&, raft::random::RngState&, int64_t*, std::size_t, int64_t, int64_t);

template void naive_knn<float, float, int64_t>(raft::resources const&,
                                               float*,
                                               int64_t*,
                                               const float*,
                                               const float*,
                                               std::size_t,
                                               std::size_t,
                                               std::size_t,
                                               uint32_t,
                                               cuvs::distance::DistanceType);
template void naive_knn<float, float, uint32_t>(raft::resources const&,
                                                float*,
                                                uint32_t*,
                                                const float*,
                                                const float*,
                                                std::size_t,
                                                std::size_t,
                                                std::size_t,
                                                uint32_t,
                                                cuvs::distance::DistanceType);
template void naive_knn<float, float, int>(raft::resources const&,
                                           float*,
                                           int*,
                                           const float*,
                                           const float*,
                                           std::size_t,
                                           std::size_t,
                                           std::size_t,
                                           uint32_t,
                                           cuvs::distance::DistanceType);

}  // namespace cuvs::c_test_helpers
