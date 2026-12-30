/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cuvs_test_helpers.hpp"

#include "neighbors/naive_knn.cuh"

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/make_blobs.cuh>
#include <raft/random/rmat_rectangular_generator.cuh>
#include <raft/random/rng.cuh>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>

namespace cuvs::test_helpers {

namespace {

template <typename OutT, typename InT>
__global__ void rmat_normalize_kernel(OutT* theta, const InT* in_vals, std::size_t max_scale)
{
  std::size_t idx = threadIdx.x;
  if (idx < max_scale) {
    auto a             = OutT(in_vals[4 * idx]);
    auto b             = OutT(in_vals[4 * idx + 1]);
    auto c             = OutT(in_vals[4 * idx + 2]);
    auto d             = OutT(in_vals[4 * idx + 3]);
    auto sum           = a + b + c + d;
    theta[4 * idx]     = a / sum;
    theta[4 * idx + 1] = b / sum;
    theta[4 * idx + 2] = c / sum;
    theta[4 * idx + 3] = d / sum;
  }
}

template <typename IdxT>
__global__ void set_bitmap_kernel(
  const IdxT* src, const IdxT* dst, uint32_t* bitmap, IdxT n_edges, IdxT n_cols)
{
  std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < static_cast<std::size_t>(n_edges)) {
    IdxT row         = src[idx];
    IdxT col         = dst[idx];
    IdxT g_idx       = row * n_cols + col;
    IdxT item_idx    = g_idx >> 5;
    uint32_t bit_idx = static_cast<uint32_t>(g_idx & 31);
    atomicOr(bitmap + item_idx, (uint32_t{1} << bit_idx));
  }
}

__global__ void popc_bitmap_kernel(const uint32_t* bitmap,
                                   std::size_t n_words,
                                   std::size_t n_bits,
                                   unsigned long long* out)
{
  unsigned long long local = 0;
  const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
  for (std::size_t w = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; w < n_words;
       w += stride) {
    uint32_t word             = bitmap[w];
    const std::size_t bit_end = (w + 1) * 32;
    if (bit_end > n_bits) {
      const std::size_t valid = n_bits - w * 32;
      word &= (valid == 0) ? 0u : ((1u << valid) - 1u);
    }
    local += static_cast<unsigned long long>(__popc(word));
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    local += __shfl_down_sync(0xffffffffu, local, offset);
  }
  if ((threadIdx.x & 31) == 0 && local != 0) { atomicAdd(out, local); }
}

template <typename IdxT, typename AccT>
__global__ void extract_kvp_values_kernel(AccT* out,
                                          const raft::KeyValuePair<IdxT, AccT>* in,
                                          std::size_t len)
{
  std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < len) { out[i] = in[i].value; }
}

}  // namespace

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
                std::uint64_t seed,
                bool row_major,
                const T* centers)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  raft::random::make_blobs<T, IdxT>(out,
                                    labels,
                                    n_rows,
                                    n_cols,
                                    n_clusters,
                                    stream.get(),
                                    row_major,
                                    centers,
                                    /* cluster_std */ nullptr,
                                    cluster_std,
                                    shuffle,
                                    center_box_min,
                                    center_box_max,
                                    seed);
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
  make_blobs<T, IdxT>(handle,
                      out,
                      labels,
                      n_rows,
                      n_cols,
                      n_clusters,
                      cluster_std,
                      shuffle,
                      center_box_min,
                      center_box_max,
                      seed,
                      /* row_major */ true,
                      /* centers */ nullptr);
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
  if constexpr (std::is_same_v<IdxT, uint64_t>) {
    cuvs::neighbors::naive_knn<EvalT, DataT, int64_t>(handle,
                                                      dist_topk,
                                                      reinterpret_cast<int64_t*>(indices_topk),
                                                      x,
                                                      y,
                                                      n_inputs,
                                                      input_len,
                                                      dim,
                                                      k,
                                                      type);
  } else {
    cuvs::neighbors::naive_knn<EvalT, DataT, IdxT>(
      handle, dist_topk, indices_topk, x, y, n_inputs, input_len, dim, k, type);
  }
}

template <typename IdxT>
IdxT rmat_generate_bitmap(raft::resources const& handle,
                          IdxT m,
                          IdxT n,
                          float sparsity,
                          uint32_t* bitmap,
                          std::size_t bitmap_words)
{
  auto stream    = raft::resource::get_cuda_stream(handle);
  IdxT r_scale   = static_cast<IdxT>(std::log2(m));
  IdxT c_scale   = static_cast<IdxT>(std::log2(n));
  IdxT n_edges   = static_cast<IdxT>(m * n * 1.0f * sparsity);
  IdxT max_scale = std::max(r_scale, c_scale);

  rmm::device_uvector<IdxT> out_src(static_cast<std::size_t>(n_edges), stream);
  rmm::device_uvector<IdxT> out_dst(static_cast<std::size_t>(n_edges), stream);
  rmm::device_uvector<float> theta(static_cast<std::size_t>(4 * max_scale), stream);

  raft::random::RngState state{2024ULL, raft::random::GeneratorType::GenPC};
  raft::random::uniform<float>(handle, state, theta.data(), theta.size(), 0.0f, 1.0f);
  rmat_normalize_kernel<float, float>
    <<<1, 256, 0, stream.get()>>>(theta.data(), theta.data(), static_cast<std::size_t>(max_scale));
  RAFT_CUDA_TRY(cudaGetLastError());

  raft::random::rmat_rectangular_gen(static_cast<IdxT*>(nullptr),
                                     out_src.data(),
                                     out_dst.data(),
                                     theta.data(),
                                     r_scale,
                                     c_scale,
                                     n_edges,
                                     stream.get(),
                                     state);

  constexpr int block_size = 256;
  int blocks               = raft::ceildiv<IdxT>(n_edges, block_size);
  if (blocks > 0) {
    set_bitmap_kernel<IdxT>
      <<<blocks, block_size, 0, stream.get()>>>(out_src.data(), out_dst.data(), bitmap, n_edges, n);
    RAFT_CUDA_TRY(cudaGetLastError());
  }

  unsigned long long zero = 0;
  rmm::device_scalar<unsigned long long> nnz(zero, stream);
  const std::size_t n_bits  = static_cast<std::size_t>(m) * static_cast<std::size_t>(n);
  const std::size_t n_words = std::min(bitmap_words, (n_bits + 31) / 32);
  if (n_words > 0) {
    const unsigned int popc_blocks = static_cast<unsigned int>(
      std::min<std::size_t>((n_words + block_size - 1) / block_size, 1024));
    popc_bitmap_kernel<<<popc_blocks, block_size, 0, stream.get()>>>(
      bitmap, n_words, n_bits, nnz.data());
    RAFT_CUDA_TRY(cudaGetLastError());
  }
  unsigned long long nnz_h = 0;
  raft::update_host(&nnz_h, nnz.data(), 1, stream);
  raft::resource::sync_stream(handle, stream);
  return static_cast<IdxT>(nnz_h);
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
template void uniform_int<int16_t>(
  raft::resources const&, raft::random::RngState&, int16_t*, std::size_t, int16_t, int16_t);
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
                                         std::uint64_t,
                                         bool,
                                         const float*);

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
INSTANTIATE_NAIVE_KNN(float, half, uint32_t);
INSTANTIATE_NAIVE_KNN(float, int8_t, uint32_t);
INSTANTIATE_NAIVE_KNN(float, uint8_t, uint32_t);
INSTANTIATE_NAIVE_KNN(float, float, uint64_t);
INSTANTIATE_NAIVE_KNN(float, half, uint64_t);
INSTANTIATE_NAIVE_KNN(float, int8_t, uint64_t);
INSTANTIATE_NAIVE_KNN(float, uint8_t, uint64_t);

#undef INSTANTIATE_NAIVE_KNN

template <typename EvalT, typename DataT, typename IdxT>
void naive_neighbor_distance(raft::resources const& handle,
                             EvalT* dist,
                             const DataT* x,
                             const DataT* queries,
                             const IdxT* neighbors,
                             std::size_t n_queries,
                             uint32_t k,
                             std::size_t n_cols,
                             cuvs::distance::DistanceType metric)
{
  std::size_t n_dists = n_queries * k;
  if (n_dists == 0) { return; }
  auto stream              = raft::resource::get_cuda_stream(handle);
  constexpr int block_size = 256;
  cuvs::neighbors::naive_neighbor_distance_kernel<EvalT, DataT, IdxT>
    <<<raft::ceildiv<std::size_t>(n_dists, block_size), block_size, 0, stream.get()>>>(
      dist, x, queries, neighbors, n_queries, k, n_cols, metric);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

#define INSTANTIATE_NAIVE_NEIGHBOR_DIST(EvalT, DataT, IdxT)                         \
  template void naive_neighbor_distance<EvalT, DataT, IdxT>(raft::resources const&, \
                                                            EvalT*,                 \
                                                            const DataT*,           \
                                                            const DataT*,           \
                                                            const IdxT*,            \
                                                            std::size_t,            \
                                                            uint32_t,               \
                                                            std::size_t,            \
                                                            cuvs::distance::DistanceType)

INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, float, uint32_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, half, uint32_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, int8_t, uint32_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, uint8_t, uint32_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, float, int64_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, half, int64_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, int8_t, int64_t);
INSTANTIATE_NAIVE_NEIGHBOR_DIST(float, uint8_t, int64_t);

#undef INSTANTIATE_NAIVE_NEIGHBOR_DIST

void sample_rows(raft::resources const& handle,
                 raft::random::RngState rng,
                 raft::device_matrix_view<const float, int64_t> input,
                 raft::device_matrix_view<float, int64_t> output)
{
  raft::matrix::sample_rows(handle, rng, input, output);
}

template int64_t rmat_generate_bitmap<int64_t>(
  raft::resources const&, int64_t, int64_t, float, uint32_t*, std::size_t);

template <typename IdxT, typename AccT>
void extract_kvp_values(AccT* out,
                        const raft::KeyValuePair<IdxT, AccT>* in,
                        std::size_t len,
                        cudaStream_t stream)
{
  if (len == 0) { return; }
  constexpr uint32_t kBlockSize = 256;
  extract_kvp_values_kernel<IdxT, AccT>
    <<<static_cast<unsigned int>((len + kBlockSize - 1) / kBlockSize), kBlockSize, 0, stream>>>(
      out, in, len);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template void extract_kvp_values<int, float>(float*,
                                             const raft::KeyValuePair<int, float>*,
                                             std::size_t,
                                             cudaStream_t);
template void extract_kvp_values<int64_t, float>(float*,
                                                 const raft::KeyValuePair<int64_t, float>*,
                                                 std::size_t,
                                                 cudaStream_t);

}  // namespace cuvs::test_helpers
