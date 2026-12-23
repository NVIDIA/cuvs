/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "directional_types.cuh"

#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/directional.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/exec_policy.hpp>

#include <thrust/extrema.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cuvs::neighbors::experimental::directional::detail {

namespace rabitq = cuvs::preprocessing::quantize::rabitq;

inline constexpr int kMeanRows = 8;

/**
 * Adds the column sums of x over this block's rows, divided by n_rows, to mean.
 * Block (32, kMeanRows); blockIdx.x picks 32 columns, blockIdx.y a chunk of rows_per_block rows.
 */
template <typename T>
RAFT_KERNEL column_mean_kernel(const T* __restrict__ x,
                               int64_t n_rows,
                               int64_t n_cols,
                               int64_t rows_per_block,
                               float* __restrict__ mean)
{
  const int64_t j  = blockIdx.x * int64_t{32} + threadIdx.x;
  const int64_t r0 = blockIdx.y * rows_per_block;
  const int64_t r1 = (r0 + rows_per_block < n_rows) ? r0 + rows_per_block : n_rows;
  float acc        = 0.0f;
  if (j < n_cols) {
    for (int64_t i = r0 + threadIdx.y; i < r1; i += kMeanRows) {
      acc += to_float(x[i * n_cols + j]);
    }
  }
  __shared__ float partial[kMeanRows][33];
  partial[threadIdx.y][threadIdx.x] = acc;
  __syncthreads();
  if (threadIdx.y == 0 && j < n_cols) {
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kMeanRows; ++k) {
      sum += partial[k][threadIdx.x];
    }
    atomicAdd(mean + j, sum / static_cast<float>(n_rows));
  }
}

/** out[i] = ||x[i] - p||^2. One warp per row. */
template <typename T>
RAFT_KERNEL dist_to_point_kernel(const T* __restrict__ x,
                                 int64_t n_rows,
                                 int64_t n_cols,
                                 const float* __restrict__ p,
                                 float* __restrict__ out)
{
  const int64_t row = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) / 32;
  const int lane    = threadIdx.x % 32;
  if (row >= n_rows) { return; }  // warp-uniform
  float acc = 0.0f;
  for (int64_t j = lane; j < n_cols; j += 32) {
    const float d = to_float(x[row * n_cols + j]) - p[j];
    acc += d * d;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
  }
  if (lane == 0) { out[row] = acc; }
}

/**
 * For every edge of nodes [node_begin, node_begin + n_nodes), one warp per edge:
 *   residuals[e, :]  = unit((R v - R u)[:rq_dim]), zero past padded_dim and for non-edges
 *   mag_sq[u, slot]  = bf16(||R v - R u||^2) over all padded_dim coordinates, 0 for non-edges
 * where e = (u - node_begin) * degree + slot.
 */
template <typename T>
RAFT_KERNEL edge_residual_kernel(const T* __restrict__ dataset,
                                 int64_t n_rows,
                                 int64_t padded_dim,
                                 const uint32_t* __restrict__ graph,
                                 int64_t degree,
                                 int64_t node_begin,
                                 int64_t n_nodes,
                                 int64_t rq_dim,
                                 float* __restrict__ residuals,
                                 uint16_t* __restrict__ mag_sq)
{
  const int64_t e = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) / 32;
  const int lane  = threadIdx.x % 32;
  if (e >= n_nodes * degree) { return; }  // warp-uniform
  const int64_t u    = node_begin + e / degree;
  const int64_t slot = e % degree;
  const int64_t v    = graph[u * degree + slot];
  float* r           = residuals + e * rq_dim;

  if (v >= n_rows) {
    for (int64_t j = lane; j < rq_dim; j += 32) {
      r[j] = 0.0f;
    }
    if (lane == 0) { mag_sq[u * degree + slot] = 0; }
    return;
  }

  const T* xu = dataset + u * padded_dim;
  const T* xv = dataset + v * padded_dim;
  float mag   = 0.0f;
  float proj  = 0.0f;
  for (int64_t j = lane; j < padded_dim; j += 32) {
    const float d = to_float(xv[j]) - to_float(xu[j]);
    mag += d * d;
    if (j < rq_dim) {
      r[j] = d;
      proj += d * d;
    }
  }
  for (int64_t j = padded_dim + lane; j < rq_dim; j += 32) {
    r[j] = 0.0f;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    mag += __shfl_xor_sync(0xFFFFFFFFu, mag, o);
    proj += __shfl_xor_sync(0xFFFFFFFFu, proj, o);
  }
  // Every lane rescales only the coordinates it wrote itself, so no synchronization is needed.
  if (proj > 0.0f) {
    const float inv       = rsqrtf(proj);
    const int64_t n_coded = rq_dim < padded_dim ? rq_dim : padded_dim;
    for (int64_t j = lane; j < n_coded; j += 32) {
      r[j] *= inv;
    }
  }
  if (lane == 0) { mag_sq[u * degree + slot] = float_to_bf16_bits(mag); }
}

/**
 * Packs the one-byte-per-dimension RaBitQ codes of a batch into sign bits and converts its scale
 * factors. One thread per (edge, word). Bits past padded_dim and all bits of non-edges are 0.
 */
RAFT_KERNEL pack_edge_codes_kernel(const uint8_t* __restrict__ codes,
                                   const float* __restrict__ delta,
                                   const uint32_t* __restrict__ graph,
                                   int64_t n_rows,
                                   int64_t padded_dim,
                                   int64_t degree,
                                   int64_t node_begin,
                                   int64_t n_nodes,
                                   int64_t rq_dim,
                                   uint32_t* __restrict__ edge_codes,
                                   half* __restrict__ edge_rescale)
{
  const int64_t n_words = rq_dim / 32;
  const int64_t total   = n_nodes * degree * n_words;
  for (int64_t t = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; t < total;
       t += int64_t{gridDim.x} * blockDim.x) {
    const int64_t e    = t / n_words;
    const int64_t w    = t % n_words;
    const int64_t u    = node_begin + e / degree;
    const int64_t slot = e % degree;
    const bool valid   = static_cast<int64_t>(graph[u * degree + slot]) < n_rows;

    uint32_t word = 0;
    if (valid) {
      const uint8_t* c = codes + e * rq_dim + w * 32;
#pragma unroll
      for (int b = 0; b < 32; ++b) {
        if (w * 32 + b < padded_dim) { word |= static_cast<uint32_t>(c[b] & 1u) << b; }
      }
    }
    edge_codes[u * (n_words * degree) + w * degree + slot] = word;

    if (w == 0) {
      float s = valid ? delta[e] : 0.0f;
      if (!isfinite(s)) { s = 0.0f; }
      edge_rescale[u * degree + slot] = __float2half(s);
    }
  }
}

template <typename T>
void rotate_dataset(raft::resources const& res,
                    const rabitq::rotator<float>& rot,
                    const T* data,
                    int64_t n_rows,
                    int64_t dim,
                    int64_t stride,
                    T* out)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  auto mr             = raft::resource::get_large_workspace_resource_ref(res);
  const int64_t pd    = rot.padded_dim;
  const int64_t batch =
    std::clamp<int64_t>(kBatchBytes / (2 * pd * static_cast<int64_t>(sizeof(float))), 1, n_rows);

  rmm::device_uvector<float> in(batch * pd, stream, mr);
  rmm::device_uvector<float> rotated(batch * pd, stream, mr);
  for (int64_t r0 = 0; r0 < n_rows; r0 += batch) {
    const int64_t rows = std::min(batch, n_rows - r0);
    copy_pad_kernel<T, float><<<grid_for(rows * pd), kBlock, 0, stream>>>(
      data + r0 * stride, stride, dim, in.data(), pd, rows);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    rabitq::rotate(res,
                   rot,
                   raft::make_device_matrix_view<const float, int64_t>(in.data(), rows, pd),
                   raft::make_device_matrix_view<float, int64_t>(rotated.data(), rows, pd));
    copy_pad_kernel<float, T>
      <<<grid_for(rows * pd), kBlock, 0, stream>>>(rotated.data(), pd, pd, out + r0 * pd, pd, rows);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
}

/** The row of x closest to the mean of x. */
template <typename T>
auto find_medoid(raft::resources const& res, const T* x, int64_t n_rows, int64_t n_cols) -> uint32_t
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  auto mr             = raft::resource::get_large_workspace_resource_ref(res);

  rmm::device_uvector<float> mean(n_cols, stream, mr);
  RAFT_CUDA_TRY(cudaMemsetAsync(mean.data(), 0, n_cols * sizeof(float), stream));
  const int64_t rows_per_block = std::max<int64_t>(1024, raft::ceildiv<int64_t>(n_rows, 65535));
  const dim3 grid(static_cast<uint32_t>(raft::ceildiv<int64_t>(n_cols, 32)),
                  static_cast<uint32_t>(raft::ceildiv<int64_t>(n_rows, rows_per_block)));
  column_mean_kernel<T>
    <<<grid, dim3(32, kMeanRows), 0, stream>>>(x, n_rows, n_cols, rows_per_block, mean.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  rmm::device_uvector<float> dist(n_rows, stream, mr);
  dist_to_point_kernel<T>
    <<<static_cast<uint32_t>(raft::ceildiv<int64_t>(n_rows * 32, kBlock)), kBlock, 0, stream>>>(
      x, n_rows, n_cols, mean.data(), dist.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  auto it = thrust::min_element(rmm::exec_policy_nosync(stream, mr), dist.begin(), dist.end());
  return static_cast<uint32_t>(it - dist.begin());
}

/**
 * Builds the index from a graph and a dataset with row stride `stride` (in elements).
 */
template <typename T>
auto build(raft::resources const& res,
           const index_params& params,
           cuvs::distance::DistanceType metric,
           raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
           const T* data,
           int64_t n_rows,
           int64_t dim,
           int64_t stride) -> index<T, uint32_t>
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("directional::build");
  using A = index_access;

  const int64_t degree = graph.extent(1);
  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct,
               "directional::build: only the L2Expanded and InnerProduct metrics are supported");
  const uint32_t k_ranks = resolve_k_ranks(params.k_ranks, dim);
  RAFT_EXPECTS(is_supported_k_ranks(k_ranks),
               "directional::build: k_ranks must be 0, 4, 8, 16 or 32 (got %u)",
               params.k_ranks);
  RAFT_EXPECTS(is_supported_degree(degree),
               "directional::build: graph degree must be 32 or 64 (got %ld)",
               static_cast<long>(degree));
  RAFT_EXPECTS(n_rows > 0 && n_rows <= kMaxRows,
               "directional::build: the dataset must have between 1 and %ld rows",
               static_cast<long>(kMaxRows));
  RAFT_EXPECTS(dim > 0, "directional::build: dim must be positive");
  RAFT_EXPECTS(stride >= dim, "directional::build: the dataset row stride is smaller than dim");
  RAFT_EXPECTS(graph.extent(0) == n_rows,
               "directional::build: the graph has %ld rows but the dataset has %ld",
               static_cast<long>(graph.extent(0)),
               static_cast<long>(n_rows));
  RAFT_EXPECTS(params.max_batch_size >= 0, "directional::build: max_batch_size must be >= 0");
  RAFT_EXPECTS(is_supported_memory_type(params.memory_type),
               "directional::build: memory_type must be raft::memory_type::device or "
               "raft::memory_type::pinned (got %d)",
               static_cast<int>(params.memory_type));

  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  auto mr             = raft::resource::get_large_workspace_resource_ref(res);

  // RaBitQ with 1-bit codes. The unbiased delta of a unit residual n is 1 / <x, n>, the rescale
  // factor the estimator needs. With ex_bits == 0 there is no per-vector scale to search for, so
  // use_fast only costs the probe that estimates the unused constant scale.
  rabitq::params qp;
  qp.ex_bits    = 0;
  qp.rotator    = params.rotator;
  qp.seed       = params.seed;
  qp.delta_mode = rabitq::delta_kind::unbiased;
  qp.use_fast   = false;

  index<T, uint32_t> idx(res, metric);
  A::dim(idx)         = static_cast<uint32_t>(dim);
  A::k_ranks(idx)     = k_ranks;
  A::memory_type(idx) = params.memory_type;
  A::rotator(idx)     = rabitq::make_rotator<float>(res, qp, dim);

  const int64_t pd      = A::rotator(idx).padded_dim;
  const int64_t rq_dim  = int64_t{8} * k_ranks;
  const int64_t n_words = rq_dim / 32;

  // The arrays of the index live in params.memory_type; the batch buffers are always on the device.
  const auto mt = params.memory_type;

  // 1. Rotated copy of the dataset.
  A::dataset(idx) = make_index_matrix<T>(res, mt, n_rows, pd);
  rotate_dataset<T>(res, A::rotator(idx), data, n_rows, dim, stride, A::dataset(idx).data_handle());
  const T* rotated = A::dataset(idx).data_handle();

  // 2. Copy of the graph.
  A::graph(idx) = make_index_matrix<uint32_t>(res, mt, n_rows, degree);
  RAFT_CUDA_TRY(cudaMemcpyAsync(A::graph(idx).data_handle(),
                                graph.data_handle(),
                                n_rows * degree * sizeof(uint32_t),
                                cudaMemcpyDefault,
                                stream));
  const uint32_t* g = A::graph(idx).data_handle();

  // 3. Entry point.
  A::medoid(idx) = find_medoid<T>(res, rotated, n_rows, pd);

  // 4. Edge codes, in batches of nodes.
  A::edge_codes(idx)   = make_index_matrix<uint32_t>(res, mt, n_rows, n_words * degree);
  A::edge_rescale(idx) = make_index_matrix<half>(res, mt, n_rows, degree);
  A::edge_mag_sq(idx)  = make_index_matrix<uint16_t>(res, mt, n_rows, degree);

  auto encoder = rabitq::make_encoder(res, qp, rq_dim);
  RAFT_EXPECTS(encoder.padded_dim == rq_dim, "directional::build: unexpected RaBitQ code width");

  // residual (float) + code (uint8) per coordinate, delta + vl per edge.
  const int64_t bytes_per_node =
    degree * (rq_dim * static_cast<int64_t>(sizeof(float) + sizeof(uint8_t)) +
              2 * static_cast<int64_t>(sizeof(float)));
  int64_t batch = params.max_batch_size > 0 ? params.max_batch_size
                                            : std::max<int64_t>(1, kBatchBytes / bytes_per_node);
  // RaBitQ takes at most INT_MAX rows per call.
  batch = std::clamp<int64_t>(batch, 1, std::numeric_limits<int>::max() / degree);
  batch = std::min(batch, n_rows);

  rmm::device_uvector<float> residuals(batch * degree * rq_dim, stream, mr);
  rmm::device_uvector<uint8_t> codes(batch * degree * rq_dim, stream, mr);
  rmm::device_uvector<float> delta(batch * degree, stream, mr);
  rmm::device_uvector<float> vl(batch * degree, stream, mr);

  for (int64_t n0 = 0; n0 < n_rows; n0 += batch) {
    const int64_t nodes   = std::min(batch, n_rows - n0);
    const int64_t n_edges = nodes * degree;

    edge_residual_kernel<T>
      <<<static_cast<uint32_t>(raft::ceildiv<int64_t>(n_edges * 32, kBlock)), kBlock, 0, stream>>>(
        rotated,
        n_rows,
        pd,
        g,
        degree,
        n0,
        nodes,
        rq_dim,
        residuals.data(),
        A::edge_mag_sq(idx).data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());

    rabitq::transform_residuals(
      res,
      encoder,
      raft::make_device_matrix_view<const float, int64_t>(residuals.data(), n_edges, rq_dim),
      raft::make_device_matrix_view<uint8_t, int64_t>(codes.data(), n_edges, rq_dim),
      raft::make_device_vector_view<float, int64_t>(delta.data(), n_edges),
      raft::make_device_vector_view<float, int64_t>(vl.data(), n_edges));

    pack_edge_codes_kernel<<<grid_for(n_edges * n_words), kBlock, 0, stream>>>(
      codes.data(),
      delta.data(),
      g,
      n_rows,
      pd,
      degree,
      n0,
      nodes,
      rq_dim,
      A::edge_codes(idx).data_handle(),
      A::edge_rescale(idx).data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

  // The batch buffers are freed on return, so finish the work that reads them.
  raft::resource::sync_stream(res);
  return idx;
}

template <typename T>
auto build(raft::resources const& res,
           const index_params& params,
           raft::device_matrix_view<const uint32_t, int64_t, raft::row_major> graph,
           raft::device_matrix_view<const T, int64_t, raft::row_major> dataset)
  -> index<T, uint32_t>
{
  return build<T>(res,
                  params,
                  params.metric,
                  graph,
                  dataset.data_handle(),
                  dataset.extent(0),
                  dataset.extent(1),
                  dataset.extent(1));
}

template <typename T>
auto build(raft::resources const& res,
           const index_params& params,
           const cuvs::neighbors::cagra::index<T, uint32_t>& cagra_index) -> index<T, uint32_t>
{
  RAFT_EXPECTS(!cagra_index.dataset_fd().has_value() && !cagra_index.graph_fd().has_value(),
               "directional::build: disk-backed CAGRA indexes are not supported");
  RAFT_EXPECTS(!cagra_index.source_indices().has_value(),
               "directional::build: CAGRA indexes with source indices are not supported");
  const auto& ds = cagra_index.dataset();
  RAFT_EXPECTS(
    ds.n_rows() > 0 && static_cast<int64_t>(ds.n_rows()) == cagra_index.graph().extent(0),
    "directional::build: the CAGRA index must hold its dataset");
  const auto data = ds.data_view();
  return build<T>(res,
                  params,
                  cagra_index.metric(),
                  cagra_index.graph(),
                  data.data_handle(),
                  data.extent(0),
                  data.extent(1),
                  static_cast<int64_t>(data.stride(0)));
}

}  // namespace cuvs::neighbors::experimental::directional::detail
