/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../util/serialize_validation.hpp"
#include "codes.cuh"
#include "common.cuh"
#include "rotation.cuh"
#include "row_file.hpp"
#include "row_order.cuh"

#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cublas_handle.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <optional>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

__device__ inline auto to_float(float x) -> float { return x; }
__device__ inline auto to_float(half x) -> float { return __half2float(x); }

/**
 * Gather rows (by `ids`, or rows [0, n_rows) when `ids` is null) of a row-major [*, dim] matrix of
 * T into a zero-padded fp32 matrix [n_rows, padded_dim], normalizing every row when asked. One warp
 * per row; norms in double precision.
 */
template <typename T>
RAFT_KERNEL gather_rows_kernel(const T* __restrict__ src,
                               const int64_t* __restrict__ ids,
                               int64_t n_rows,
                               uint32_t dim,
                               uint32_t padded_dim,
                               bool normalize,
                               float* __restrict__ out)
{
  const int lane        = threadIdx.x & 31;
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  for (int64_t i = warp0; i < n_rows; i += n_warps) {
    const int64_t row = ids != nullptr ? ids[i] : i;
    const T* x        = src + row * dim;
    float scale       = 1.0f;
    if (normalize) {
      double s = 0;
      for (uint32_t d = lane; d < dim; d += 32) {
        const double v = to_float(x[d]);
        s += v * v;
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        s += __shfl_xor_sync(0xffffffffu, s, o);
      }
      scale = s > 0 ? static_cast<float>(1.0 / sqrt(s)) : 0.0f;
    }
    float* y = out + i * padded_dim;
    for (uint32_t d = lane; d < padded_dim; d += 32) {
      y[d] = d < dim ? to_float(x[d]) * scale : 0.0f;
    }
  }
}

/** residuals[i] -= rotated_centers[labels[i]] */
RAFT_KERNEL subtract_centers_kernel(float* __restrict__ residuals,
                                    const uint32_t* __restrict__ labels,
                                    const float* __restrict__ rotated_centers,
                                    int64_t n_rows,
                                    uint32_t padded_dim)
{
  const int64_t total = n_rows * padded_dim;
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < total;
       i += int64_t{gridDim.x} * blockDim.x) {
    const int64_t row = i / padded_dim;
    const uint32_t d  = static_cast<uint32_t>(i % padded_dim);
    residuals[i] -= rotated_centers[int64_t{labels[row]} * padded_dim + d];
  }
}

RAFT_KERNEL histogram_kernel(const uint32_t* __restrict__ labels,
                             int64_t n_rows,
                             uint32_t* __restrict__ sizes)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n_rows;
       i += int64_t{gridDim.x} * blockDim.x) {
    atomicAdd(sizes + labels[i], 1u);
  }
}

RAFT_KERNEL widen_sizes_kernel(const uint32_t* __restrict__ sizes,
                               uint32_t n_lists,
                               int64_t* __restrict__ out)
{
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i <= n_lists;
       i += gridDim.x * blockDim.x) {
    out[i] = i < n_lists ? sizes[i] : 0;
  }
}

RAFT_KERNEL iota_kernel(int64_t* __restrict__ out, int64_t n, int64_t stride)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    out[i] = i * stride;
  }
}

/** Upward-rounded L2 norm of every row, in double precision (one warp per row). */
RAFT_KERNEL row_norms_kernel(const float* __restrict__ x,
                             int64_t n_rows,
                             uint32_t dim,
                             float* __restrict__ norms)
{
  const int lane        = threadIdx.x & 31;
  const int64_t warp0   = (blockIdx.x * int64_t{blockDim.x} + threadIdx.x) >> 5;
  const int64_t n_warps = (int64_t{gridDim.x} * blockDim.x) >> 5;
  for (int64_t i = warp0; i < n_rows; i += n_warps) {
    double s = 0;
    for (uint32_t d = lane; d < dim; d += 32) {
      const double v = x[i * dim + d];
      s += v * v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      s += __shfl_xor_sync(0xffffffffu, s, o);
    }
    if (lane == 0) { norms[i] = __double2float_ru(sqrt(s)); }
  }
}

/** First index of every label's run in a batch's sorted labels. */
RAFT_KERNEL run_starts_kernel(const uint32_t* __restrict__ sorted,
                              int64_t n,
                              int64_t* __restrict__ start)
{
  for (int64_t j = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; j < n;
       j += int64_t{gridDim.x} * blockDim.x) {
    if (j == 0 || sorted[j] != sorted[j - 1]) { start[sorted[j]] = j; }
  }
}

/**
 * List-major positions of a batch's rows: the rows of a list in dataset order after the list's
 * rows of earlier batches (`cursor`), so ids ascend within every list.
 */
RAFT_KERNEL batch_positions_kernel(const uint32_t* __restrict__ sorted,
                                   const int64_t* __restrict__ order,
                                   int64_t n,
                                   const int64_t* __restrict__ start,
                                   const int64_t* __restrict__ list_offsets,
                                   const int64_t* __restrict__ cursor,
                                   int64_t* __restrict__ positions)
{
  for (int64_t j = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; j < n;
       j += int64_t{gridDim.x} * blockDim.x) {
    const uint32_t l    = sorted[j];
    positions[order[j]] = list_offsets[l] + cursor[l] + (j - start[l]);
  }
}

/** Advance every list's cursor by its rows in the batch (after batch_positions_kernel). */
RAFT_KERNEL advance_cursors_kernel(const uint32_t* __restrict__ sorted,
                                   int64_t n,
                                   const int64_t* __restrict__ start,
                                   int64_t* __restrict__ cursor)
{
  for (int64_t j = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; j < n;
       j += int64_t{gridDim.x} * blockDim.x) {
    if (j == n - 1 || sorted[j] != sorted[j + 1]) { cursor[sorted[j]] += j - start[sorted[j]] + 1; }
  }
}

/**
 * ids[positions[i]] = first + i (the id map, in device or device-accessible host memory; every
 * dataset index is at most kMaxIndexRows, so it fits `id_map_t`).
 */
RAFT_KERNEL scatter_ids_kernel(const int64_t* __restrict__ positions,
                               int64_t n,
                               int64_t first,
                               id_map_t* __restrict__ ids)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    ids[positions[i]] = static_cast<id_map_t>(first + i);
  }
}

/**
 * Positions of the batches of a pass in dataset order: a stable sort of each batch's labels and a
 * running per-list cursor, so every pass gives every row the same position with O(batch + n_lists)
 * device memory.
 */
class batch_positioner {
 public:
  batch_positioner(raft::resources const& res, uint32_t n_lists, int64_t batch)
    : res_(res),
      n_lists_(n_lists),
      sorted_(batch,
              raft::resource::get_cuda_stream(res),
              raft::resource::get_workspace_resource_ref(res)),
      iota_(batch,
            raft::resource::get_cuda_stream(res),
            raft::resource::get_workspace_resource_ref(res)),
      order_(batch,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res)),
      start_(n_lists,
             raft::resource::get_cuda_stream(res),
             raft::resource::get_workspace_resource_ref(res)),
      cursor_(n_lists,
              raft::resource::get_cuda_stream(res),
              raft::resource::get_workspace_resource_ref(res)),
      end_bit_(
        std::max(1, static_cast<int>(std::ceil(std::log2(static_cast<double>(n_lists) + 1)))))
  {
    auto stream = raft::resource::get_cuda_stream(res);
    iota_kernel<<<grid_for(batch, 256), 256, 0, stream.get()>>>(iota_.data(), batch, 1);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    reset();
  }
  void reset()
  {
    RAFT_CUDA_TRY(cudaMemsetAsync(
      cursor_.data(), 0, sizeof(int64_t) * n_lists_, raft::resource::get_cuda_stream(res_).get()));
  }
  /** Positions [count] of the next batch of a pass, from its labels [count] (device). */
  void next(const uint32_t* labels, int64_t count, const int64_t* list_offsets, int64_t* positions)
  {
    auto stream      = raft::resource::get_cuda_stream(res_);
    size_t tmp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  tmp_bytes,
                                                  labels,
                                                  sorted_.data(),
                                                  iota_.data(),
                                                  order_.data(),
                                                  count,
                                                  0,
                                                  end_bit_,
                                                  stream.get()));
    rmm::device_uvector<char> tmp(
      tmp_bytes, stream, raft::resource::get_workspace_resource_ref(res_));
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(tmp.data(),
                                                  tmp_bytes,
                                                  labels,
                                                  sorted_.data(),
                                                  iota_.data(),
                                                  order_.data(),
                                                  count,
                                                  0,
                                                  end_bit_,
                                                  stream.get()));
    run_starts_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
      sorted_.data(), count, start_.data());
    batch_positions_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
      sorted_.data(), order_.data(), count, start_.data(), list_offsets, cursor_.data(), positions);
    advance_cursors_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
      sorted_.data(), count, start_.data(), cursor_.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

 private:
  raft::resources const& res_;
  uint32_t n_lists_;
  rmm::device_uvector<uint32_t> sorted_;
  rmm::device_uvector<int64_t> iota_, order_, start_, cursor_;
  int end_bit_;
};

/**
 * Brings rows of a dataset on host or device to the device, batch by batch. A host dataset (for
 * example an mmap of a file) is read sequentially into two pinned staging buffers in turn, each
 * copied asynchronously to its own device buffer: the host copy of a batch overlaps the device
 * work of the previous one, and a staging buffer is reused only once its copy is done (an event,
 * not a stream synchronization).
 */
template <typename T>
class row_stager {
 public:
  row_stager(raft::resources const& res, const T* data, uint32_t dim, bool on_host, int64_t batch)
    : res_(res), data_(data), dim_(dim), on_host_(on_host)
  {
    if (!on_host_) { return; }
    auto stream = raft::resource::get_cuda_stream(res);
    for (int i = 0; i < 2; i++) {
      pinned_[i].emplace(raft::make_pinned_vector<T, int64_t>(res, batch * dim));
      device_[i].emplace(
        batch * dim, stream, raft::resource::get_large_workspace_resource_ref(res));
      RAFT_CUDA_TRY(cudaEventCreateWithFlags(&copied_[i], cudaEventDisableTiming));
    }
  }
  row_stager(const row_stager&)                    = delete;
  auto operator=(const row_stager&) -> row_stager& = delete;
  ~row_stager()
  {
    for (auto& e : copied_) {
      if (e != nullptr) {
        cudaEventSynchronize(e);
        cudaEventDestroy(e);
      }
    }
  }

  /**
   * The contiguous rows [first, first + count) on the device (valid until the next-but-one call).
   */
  auto contiguous(int64_t first, int64_t count) -> const T*
  {
    if (!on_host_) { return data_ + first * dim_; }
    return stage([&](T* dst) { std::memcpy(dst, data_ + first * dim_, sizeof(T) * count * dim_); },
                 count);
  }

  /** The rows `ids` (host, [count]) on the device, in that order. */
  auto gathered(const int64_t* ids, int64_t count) -> const T*
  {
    RAFT_EXPECTS(on_host_, "row_stager: gathers are for host datasets");
    return stage(
      [&](T* dst) {
        for (int64_t i = 0; i < count; i++) {
          std::memcpy(dst + i * dim_, data_ + ids[i] * dim_, sizeof(T) * dim_);
        }
      },
      count);
  }

 private:
  template <typename Fill>
  auto stage(Fill fill, int64_t count) -> const T*
  {
    auto stream = raft::resource::get_cuda_stream(res_);
    const int i = next_;
    next_       = 1 - next_;
    RAFT_CUDA_TRY(cudaEventSynchronize(copied_[i]));  // the previous copy out of this buffer
    fill(pinned_[i]->data_handle());
    RAFT_CUDA_TRY(cudaMemcpyAsync(device_[i]->data(),
                                  pinned_[i]->data_handle(),
                                  sizeof(T) * count * dim_,
                                  cudaMemcpyHostToDevice,
                                  stream.get()));
    RAFT_CUDA_TRY(cudaEventRecord(copied_[i], stream.get()));
    return device_[i]->data();
  }

  raft::resources const& res_;
  const T* data_;
  uint32_t dim_;
  bool on_host_;
  int next_ = 0;
  std::optional<raft::pinned_vector<T, int64_t>> pinned_[2];
  std::optional<rmm::device_uvector<T>> device_[2];
  cudaEvent_t copied_[2] = {nullptr, nullptr};
};

inline void check_build_params(const bitplane_index_params& params, int64_t n_rows, uint32_t dim)
{
  check_metric(params.metric);
  const auto n_levels = resolve_level_bits(params.bits_per_dim, params.level_bits).size();
  RAFT_EXPECTS(params.device_levels <= n_levels,
               "ivf_rabitq bit-plane index: device_levels must be at most the number of levels");
  RAFT_EXPECTS(params.id_map == memory_placement::device || params.id_map == memory_placement::host,
               "ivf_rabitq bit-plane index: invalid id map placement");
  RAFT_EXPECTS(n_rows > 0 && dim > 0, "ivf_rabitq bit-plane index: empty dataset");
  RAFT_EXPECTS(dim <= kMaxDim,
               "ivf_rabitq bit-plane index: at most %u dimensions are supported, got %u",
               kMaxDim,
               dim);
  RAFT_EXPECTS(params.n_lists > 0 && params.n_lists <= cuvs::util::kMaxIvfNLists,
               "ivf_rabitq bit-plane index: n_lists must be in [1, %u]",
               cuvs::util::kMaxIvfNLists);
  RAFT_EXPECTS(n_rows >= params.n_lists,
               "ivf_rabitq bit-plane index: the number of rows must be at least n_lists");
  RAFT_EXPECTS(n_rows <= kMaxIndexRows,
               "ivf_rabitq bit-plane index: at most 2^31 - 1 rows are supported");
  RAFT_EXPECTS(params.batch_size > 0, "ivf_rabitq bit-plane index: batch_size must be positive");
  RAFT_EXPECTS(params.max_train_points_per_cluster > 0,
               "ivf_rabitq bit-plane index: max_train_points_per_cluster must be positive");
  RAFT_EXPECTS(params.level0_factors == factor_dtype::float32 ||
                 params.level0_factors == factor_dtype::float16,
               "ivf_rabitq bit-plane index: invalid level0_factors");
}

/**
 * Build a bit-plane index (see bitplane_index_params for the memory plan of a batch).
 *
 * 1. k-means (balanced, or Lloyd's) on a strided sample (normalized rows for the cosine metric),
 *    staged in batches;
 * 2. pass 1 over the rows: the list of every row (pinned host memory), list sizes and offsets;
 * 3. with `row_file_path`: the list-major positions of the rows (a pass over the labels), and the
 *    rows written in that order, while the index's arrays are not allocated yet (a host dataset's
 *    writer sizes its buffer from the host memory available);
 * 4. the index arrays; the rotation (Haar matrix or fht_kac) and the encoder, both on the code
 *    dimension round_up(dim, 64); the rotated centroids;
 * 5. pass 2: batches of rows in dataset order: list-major positions (stable within a list),
 *    rotate, subtract the rotated centroid of each row's list, quantize (codes only; the quantizer
 *    does not see the centroid), and write every level's codes and factors (with the row's own
 *    centroid) and the row's id to its position, wherever the index keeps them;
 * 6. pass 3, for fp16 level-0 factors: the per-list scales are the maxima of pass 2; the level-0
 *    factors are computed again and stored as fp16.
 */
template <typename T>
auto build(raft::resources const& res,
           const bitplane_index_params& params,
           const T* dataset,
           int64_t n_rows,
           uint32_t dim,
           bool on_host) -> bitplane_index<T, int64_t>
{
  check_build_params(params, n_rows, dim);
  if (!params.row_file_path.empty() && on_host) {
    // a host dataset mapped from the output file: writing the output would replace the dataset's
    // file (a device dataset's source is not known here)
    if (const auto mapped = identity_of_mapping(dataset)) {
      refuse_output_over_input(*mapped,
                               "the file the dataset is mapped from",
                               params.row_file_path,
                               "ivf_rabitq bit-plane index");
    }
  }
  const auto level_bits     = resolve_level_bits(params.bits_per_dim, params.level_bits);
  const auto layout         = make_level_layout(level_bits);
  const bool cosine         = params.metric == cuvs::distance::DistanceType::CosineExpanded;
  const bool l2             = is_l2_score(params.metric);
  const uint32_t padded_dim = raft::round_up_safe<uint32_t>(dim, kChunkDim);
  const uint32_t n_lists    = params.n_lists;
  const bool f16            = params.level0_factors == factor_dtype::float16;
  auto stream               = raft::resource::get_cuda_stream(res);
  auto workspace            = raft::resource::get_workspace_resource_ref(res);
  auto big                  = raft::resource::get_large_workspace_resource_ref(res);
  const int64_t batch       = std::min<int64_t>(params.batch_size, n_rows);
  row_stager<T> stager(res, dataset, dim, on_host, batch);

  // 1. k-means on a strided sample, staged batch by batch (the balanced k-means also assigns the
  //    rows; Lloyd's centers are L2 centers, and its rows are assigned in L2)
  const bool balanced = params.kmeans_type == cuvs::cluster::kmeans::kmeans_type::KMeansBalanced;
  cuvs::cluster::kmeans::balanced_params kmeans_params;
  kmeans_params.n_iters = params.kmeans_n_iters;
  kmeans_params.metric  = balanced && params.metric == cuvs::distance::DistanceType::InnerProduct
                            ? cuvs::distance::DistanceType::InnerProduct
                            : cuvs::distance::DistanceType::L2Expanded;
  auto centers          = raft::make_device_matrix<float, int64_t>(res, n_lists, dim);
  {
    const int64_t n_train =
      std::min<int64_t>(n_rows, int64_t{params.max_train_points_per_cluster} * n_lists);
    const int64_t stride = n_rows / n_train;
    rmm::device_uvector<float> trainset(n_train * dim, stream, big);
    std::vector<int64_t> host_ids;
    rmm::device_uvector<int64_t> dev_ids(0, stream, workspace);
    for (int64_t first = 0; first < n_train; first += batch) {
      const int64_t count = std::min(batch, n_train - first);
      const T* src        = nullptr;
      const int64_t* ids  = nullptr;
      if (on_host) {
        host_ids.resize(count);
        for (int64_t i = 0; i < count; i++) {
          host_ids[i] = (first + i) * stride;
        }
        src = stager.gathered(host_ids.data(), count);
      } else {
        dev_ids.resize(count, stream);
        iota_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(dev_ids.data(), count, stride);
        RAFT_CUDA_TRY(cudaPeekAtLastError());
        // the sample rows first * stride + i * stride
        src = dataset + first * stride * dim;
        ids = dev_ids.data();
      }
      gather_rows_kernel<T><<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        src, ids, count, dim, dim, cosine, trainset.data() + first * dim);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    const auto train =
      raft::make_device_matrix_view<const float, int64_t>(trainset.data(), n_train, dim);
    if (balanced) {
      cuvs::cluster::kmeans::fit(res, kmeans_params, train, centers.view());
    } else {
      cuvs::cluster::kmeans::params lloyd;
      lloyd.n_clusters     = static_cast<int>(n_lists);
      lloyd.init           = cuvs::cluster::kmeans::params::InitMethod::Random;
      lloyd.max_iter       = static_cast<int>(params.kmeans_n_iters);
      lloyd.tol            = 1e-5;
      lloyd.metric         = cuvs::distance::DistanceType::L2Expanded;
      lloyd.rng_state.seed = params.seed;
      float inertia        = 0;
      int64_t n_iter       = 0;
      cuvs::cluster::kmeans::fit(res,
                                 lloyd,
                                 train,
                                 std::nullopt,
                                 centers.view(),
                                 raft::make_host_scalar_view(&inertia),
                                 raft::make_host_scalar_view(&n_iter));
    }
  }

  // 2. pass 1: the list of every row (kept in pinned host memory), the list sizes and offsets
  rmm::device_uvector<uint32_t> list_sizes(n_lists, stream, workspace);
  rmm::device_uvector<int64_t> list_offsets(int64_t{n_lists} + 1, stream, workspace);
  RAFT_CUDA_TRY(cudaMemsetAsync(list_sizes.data(), 0, sizeof(uint32_t) * n_lists, stream.get()));
  auto labels = raft::make_pinned_vector<uint32_t, int64_t>(res, n_rows);
  rmm::device_uvector<uint32_t> batch_labels(batch, stream, workspace);
  {
    rmm::device_uvector<float> buf(batch * dim, stream, big);
    for (int64_t first = 0; first < n_rows; first += batch) {
      const int64_t count = std::min(batch, n_rows - first);
      const T* src        = stager.contiguous(first, count);
      gather_rows_kernel<T><<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        src, nullptr, count, dim, dim, cosine, buf.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      cuvs::cluster::kmeans::predict(
        res,
        kmeans_params,
        raft::make_device_matrix_view<const float, int64_t>(buf.data(), count, dim),
        raft::make_const_mdspan(centers.view()),
        raft::make_device_vector_view<uint32_t, int64_t>(batch_labels.data(), count));
      histogram_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
        batch_labels.data(), count, list_sizes.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      raft::copy(labels.data_handle() + first, batch_labels.data(), count, stream);
    }
  }
  {
    rmm::device_uvector<int64_t> wide(int64_t{n_lists} + 1, stream, workspace);
    widen_sizes_kernel<<<grid_for(int64_t{n_lists} + 1, 256), 256, 0, stream.get()>>>(
      list_sizes.data(), n_lists, wide.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    size_t tmp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
      nullptr, tmp_bytes, wide.data(), list_offsets.data(), n_lists + 1, stream.get()));
    rmm::device_uvector<char> tmp(tmp_bytes, stream, workspace);
    RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(
      tmp.data(), tmp_bytes, wide.data(), list_offsets.data(), n_lists + 1, stream.get()));
  }
  raft::resource::sync_stream(res);  // the host labels of the last batch

  // 3. the rows in the index's order (row_file_path), from the positions of a pass over the labels
  //    (the positions pass 2 gives the rows), before the index's arrays are allocated: a host
  //    dataset's writer sizes its buffer from the host memory available, which the index's refine
  //    levels in pinned memory would take
  batch_positioner positioner(res, n_lists, batch);
  rmm::device_uvector<int64_t> positions(batch, stream, workspace);
  if (!params.row_file_path.empty()) {
    rmm::device_uvector<id_map_t> ids(n_rows, stream, big);
    positioner.reset();
    for (int64_t first = 0; first < n_rows; first += batch) {
      const int64_t count = std::min(batch, n_rows - first);
      raft::copy(batch_labels.data(), labels.data_handle() + first, count, stream);
      positioner.next(batch_labels.data(), count, list_offsets.data(), positions.data());
      scatter_ids_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
        positions.data(), count, first, ids.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
    if (on_host) {
      write_index_ordered_rows_from_host(
        res, ids.data(), n_rows, dim, dataset, params.row_file_path);
    } else {
      write_index_ordered_rows(res, ids.data(), n_rows, dim, dataset, params.row_file_path);
    }
  }

  // 4. the index (level 0 and its factors in device memory, the rest where params place them),
  //    the rotation, the encoder and the rotated centroids
  bitplane_index<T, int64_t> index(res,
                                   params.metric,
                                   n_rows,
                                   dim,
                                   n_lists,
                                   level_bits,
                                   params.rotation,
                                   params.level0_factors,
                                   params.device_levels,
                                   params.id_map,
                                   params.refine_records);
  preprocessing::quantize::rabitq::params qparams;
  qparams.ex_bits  = layout.total_bits - 1;
  qparams.rotator  = preprocessing::quantize::rabitq::rotator_kind::fht_kac;
  qparams.seed     = params.seed;
  qparams.use_fast = params.fast_quantize;
  index.set_encoder(preprocessing::quantize::rabitq::make_encoder(res, qparams, padded_dim));
  if (params.rotation == rotation_kind::haar) {
    make_haar_rotation(res, params.seed, index.rotation_matrix());
  } else {
    index.fht_rotator() =
      preprocessing::quantize::rabitq::make_rotator<float>(res, qparams, padded_dim);
  }
  raft::copy(index.centers().data_handle(), centers.data_handle(), int64_t{n_lists} * dim, stream);
  row_norms_kernel<<<grid_for(int64_t{n_lists} * 32, 256), 256, 0, stream.get()>>>(
    index.centers().data_handle(), n_lists, dim, index.center_norms().data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  {
    rmm::device_uvector<float> padded(int64_t{n_lists} * padded_dim, stream, workspace);
    gather_rows_kernel<float><<<grid_for(int64_t{n_lists} * 32, 256), 256, 0, stream.get()>>>(
      index.centers().data_handle(), nullptr, n_lists, dim, padded_dim, false, padded.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    rotate_rows(res, index, padded.data(), index.rotated_centers().data_handle(), n_lists);
  }
  raft::copy(index.list_sizes().data_handle(), list_sizes.data(), n_lists, stream);
  raft::copy(index.list_offsets().data_handle(), list_offsets.data(), int64_t{n_lists} + 1, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    index.max_residual_norms().data_handle(), 0, sizeof(float) * n_lists, stream.get()));

  // 5. pass 2 (and pass 3 for fp16 level-0 factors): encode in dataset order, each row's codes,
  //    factors and id written to its list-major position, wherever the index keeps them
  rmm::device_uvector<float> max0(f16 ? int64_t{n_lists} * 4 : 0, stream, workspace);
  if (f16) { RAFT_CUDA_TRY(cudaMemsetAsync(max0.data(), 0, max0.size() * 4, stream.get())); }
  rmm::device_uvector<float4> batch_f0(f16 ? batch : 0, stream, workspace);
  rmm::device_uvector<float> x(batch * padded_dim, stream, big);
  rmm::device_uvector<float> r(batch * padded_dim, stream, big);
  rmm::device_uvector<uint8_t> codes(batch * padded_dim, stream, big);
  rmm::device_uvector<float> qfactors(batch * 3, stream, workspace);
  // one pass: positions, residuals and codes of every batch, then `sink(first, count)`
  auto encode_pass = [&](auto&& sink) {
    positioner.reset();
    for (int64_t first = 0; first < n_rows; first += batch) {
      const int64_t count = std::min(batch, n_rows - first);
      raft::copy(batch_labels.data(), labels.data_handle() + first, count, stream);
      positioner.next(
        batch_labels.data(), count, index.list_offsets().data_handle(), positions.data());
      const T* src = stager.contiguous(first, count);
      gather_rows_kernel<T><<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        src, nullptr, count, dim, padded_dim, cosine, x.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      rotate_rows(res, index, x.data(), r.data(), count);
      subtract_centers_kernel<<<grid_for(count * padded_dim, 256, 4), 256, 0, stream.get()>>>(
        r.data(), batch_labels.data(), index.rotated_centers().data_handle(), count, padded_dim);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      // codes only: they do not depend on the centroid, and the factors are the level kernel's
      preprocessing::quantize::rabitq::transform_residuals(
        res,
        index.encoder(),
        raft::make_device_matrix_view<const float, int64_t>(r.data(), count, padded_dim),
        std::nullopt,
        raft::make_device_matrix_view<uint8_t, int64_t>(codes.data(), count, padded_dim),
        raft::make_device_matrix_view<float, int64_t>(qfactors.data(), count, 3));
      sink(first, count);
    }
  };
  {
    const auto levels  = index_levels<uint8_t*>(index);
    const auto factors = index_factor_rows(index);  // level 0: none with fp16 factors
    // the padding of the records and the tails of their blocks
    for (uint32_t k = 1; k < index.n_levels(); k++) {
      RAFT_CUDA_TRY(cudaMemsetAsync(index.level_data(k), 0, index.level_bytes(k), stream.get()));
    }
    encode_pass([&](int64_t first, int64_t count) {
      scatter_ids_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
        positions.data(), count, first, index.indices().data_handle());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      pack_levels(res, codes.data(), count, padded_dim, layout, positions.data(), levels);
      level_factors_kernel<<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        r.data(),
        codes.data(),
        batch_labels.data(),
        index.rotated_centers().data_handle(),
        count,
        padded_dim,
        layout,
        l2,
        positions.data(),
        factors,
        index.max_residual_norms().data_handle(),
        f16 ? max0.data() : nullptr);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    });
  }
  if (f16) {
    // the per-list scales are known only now: pass 3 recomputes the level-0 factors
    raft::copy(
      index.level0_factor_scales().data_handle(), max0.data(), int64_t{n_lists} * 4, stream);
    factor_scales_kernel<<<grid_for(int64_t{n_lists} * 4, 256), 256, 0, stream.get()>>>(
      index.level0_factor_scales().data_handle(), int64_t{n_lists} * 4);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    level_ptrs<uint8_t*> factors{};
    factors.p[0]      = reinterpret_cast<uint8_t*>(batch_f0.data());
    factors.stride[0] = kRecordFactorBytes;
    encode_pass([&](int64_t, int64_t count) {
      level_factors_kernel<<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        r.data(),
        codes.data(),
        batch_labels.data(),
        index.rotated_centers().data_handle(),
        count,
        padded_dim,
        layout,
        l2,
        nullptr,
        factors,
        index.max_residual_norms().data_handle(),
        nullptr);
      factors_to_half_kernel<<<grid_for(count, 256), 256, 0, stream.get()>>>(
        batch_f0.data(),
        batch_labels.data(),
        positions.data(),
        index.level0_factor_scales().data_handle(),
        count,
        index.level0_factors_half().data_handle());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    });
  }

  index.set_rotation_error(measure_rotation_error(res, index));
  // a fingerprint of the dataset, checked when a row file is attached
  index.set_row_fingerprint(make_row_fingerprint(res, index, dataset, on_host));
  if (!on_host) {
    index.update_rows(res, raft::make_device_matrix_view<const T, int64_t>(dataset, n_rows, dim));
  }
  raft::resource::sync_stream(res);
  return index;
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
