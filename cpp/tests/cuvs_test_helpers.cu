/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cuvs_test_helpers.hpp"

#include "neighbors/naive_knn.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/random/make_blobs.cuh>
#include <raft/random/rng.cuh>

namespace cuvs::test_helpers {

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

template <typename T>
void normal(raft::resources const& handle,
            raft::random::RngState& rng,
            T* out,
            std::size_t len,
            T mean,
            T stddev)
{
  raft::random::normal(handle, rng, out, len, mean, stddev);
}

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
                std::uint64_t seed)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::random::make_blobs<T, IdxT>(out,
                                    labels,
                                    n_rows,
                                    n_cols,
                                    n_clusters,
                                    stream.get(),
                                    /* row_major */ true,
                                    /* centers */ nullptr,
                                    /* cluster_std */ nullptr,
                                    cluster_std,
                                    shuffle,
                                    center_box_min,
                                    center_box_max,
                                    seed);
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
template void uniform_int<uint32_t>(
  raft::resources const&, raft::random::RngState&, uint32_t*, std::size_t, uint32_t, uint32_t);
template void uniform_int<int64_t>(
  raft::resources const&, raft::random::RngState&, int64_t*, std::size_t, int64_t, int64_t);

template void normal<float>(
  raft::resources const&, raft::random::RngState&, float*, std::size_t, float, float);
template void normal<double>(
  raft::resources const&, raft::random::RngState&, double*, std::size_t, double, double);

template void make_blobs<float, int>(
  raft::resources const&, float*, int*, int, int, int, float, bool, float, float, std::uint64_t);
template void make_blobs<double, int>(raft::resources const&,
                                      double*,
                                      int*,
                                      int,
                                      int,
                                      int,
                                      double,
                                      bool,
                                      double,
                                      double,
                                      std::uint64_t);
template void make_blobs<float, int64_t>(raft::resources const&,
                                         float*,
                                         int64_t*,
                                         int64_t,
                                         int64_t,
                                         int64_t,
                                         float,
                                         bool,
                                         float,
                                         float,
                                         std::uint64_t);

#define INSTANTIATE_NAIVE_KNN(EvalT, DataT, IdxT)                     \
  template void naive_knn<EvalT, DataT, IdxT>(raft::resources const&, \
                                              EvalT*,                 \
                                              IdxT*,                  \
                                              const DataT*,           \
                                              const DataT*,           \
                                              std::size_t,            \
                                              std::size_t,            \
                                              std::size_t,            \
                                              uint32_t,               \
                                              cuvs::distance::DistanceType)

INSTANTIATE_NAIVE_KNN(float, float, int64_t);
INSTANTIATE_NAIVE_KNN(float, half, int64_t);
INSTANTIATE_NAIVE_KNN(float, int8_t, int64_t);
INSTANTIATE_NAIVE_KNN(float, uint8_t, int64_t);
INSTANTIATE_NAIVE_KNN(float, float, uint32_t);
INSTANTIATE_NAIVE_KNN(float, int8_t, uint32_t);
INSTANTIATE_NAIVE_KNN(float, uint8_t, uint32_t);
INSTANTIATE_NAIVE_KNN(float, float, uint64_t);
INSTANTIATE_NAIVE_KNN(float, half, uint64_t);
INSTANTIATE_NAIVE_KNN(float, int8_t, uint64_t);
INSTANTIATE_NAIVE_KNN(float, uint8_t, uint64_t);

#undef INSTANTIATE_NAIVE_KNN

}  // namespace cuvs::test_helpers
