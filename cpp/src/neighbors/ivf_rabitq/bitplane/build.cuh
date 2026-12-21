/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../util/serialize_validation.hpp"
#include "codes.cuh"
#include "common.cuh"
#include "rotation.cuh"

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

/** inverse[perm[p]] = p */
RAFT_KERNEL inverse_permutation_kernel(const int64_t* __restrict__ perm,
                                       int64_t n,
                                       int64_t* __restrict__ inverse)
{
  for (int64_t p = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; p < n;
       p += int64_t{gridDim.x} * blockDim.x) {
    inverse[perm[p]] = p;
  }
}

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
  RAFT_EXPECTS(params.device_levels == 0 || params.device_levels == n_levels,
               "ivf_rabitq bit-plane index: levels in host memory are not supported yet "
               "(device_levels must be 0 or the number of levels)");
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
  RAFT_EXPECTS(n_rows < (int64_t{1} << 31),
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
 * 2. labels of every row, in dataset order; list sizes and offsets; the list-major position of
 *    every row by a stable radix sort on the labels (ids ascending within a list);
 * 3. the rotation (Haar matrix or fht_kac) and the encoder, both on the code dimension
 *    round_up(dim, 64); the rotated centroids;
 * 4. batches of rows in dataset order: rotate, subtract the rotated centroid of each row's list,
 *    quantize (codes only; the quantizer does not see the centroid), and write every level's codes
 *    and factors (with the row's own centroid) to the row's list-major position;
 * 5. fp16 level-0 factors from the fp32 ones and per-list maxima, when asked.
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

  // 2. labels in dataset order, list-major positions
  rmm::device_uvector<uint32_t> labels(n_rows, stream, big);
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
        raft::make_device_vector_view<uint32_t, int64_t>(labels.data() + first, count));
    }
  }
  rmm::device_uvector<int64_t> perm(n_rows, stream, big);
  rmm::device_uvector<int64_t> positions(n_rows, stream, big);
  {
    rmm::device_uvector<uint32_t> sorted_labels(n_rows, stream, big);
    rmm::device_uvector<int64_t> ids(n_rows, stream, big);
    iota_kernel<<<grid_for(n_rows, 256), 256, 0, stream.get()>>>(ids.data(), n_rows, 1);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    const int end_bit =
      std::max(1, static_cast<int>(std::ceil(std::log2(static_cast<double>(n_lists) + 1))));
    size_t tmp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(nullptr,
                                                  tmp_bytes,
                                                  labels.data(),
                                                  sorted_labels.data(),
                                                  ids.data(),
                                                  perm.data(),
                                                  n_rows,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    rmm::device_uvector<char> tmp(tmp_bytes, stream, workspace);
    RAFT_CUDA_TRY(cub::DeviceRadixSort::SortPairs(tmp.data(),
                                                  tmp_bytes,
                                                  labels.data(),
                                                  sorted_labels.data(),
                                                  ids.data(),
                                                  perm.data(),
                                                  n_rows,
                                                  0,
                                                  end_bit,
                                                  stream.get()));
    inverse_permutation_kernel<<<grid_for(n_rows, 256), 256, 0, stream.get()>>>(
      perm.data(), n_rows, positions.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

  // 3. rotation, encoder, rotated centroids, lists
  bitplane_index<T, int64_t> index(res,
                                   params.metric,
                                   n_rows,
                                   dim,
                                   n_lists,
                                   level_bits,
                                   params.rotation,
                                   params.level0_factors,
                                   params.device_levels);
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
  RAFT_CUDA_TRY(
    cudaMemsetAsync(index.list_sizes().data_handle(), 0, sizeof(uint32_t) * n_lists, stream.get()));
  histogram_kernel<<<grid_for(n_rows, 256), 256, 0, stream.get()>>>(
    labels.data(), n_rows, index.list_sizes().data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  {
    rmm::device_uvector<int64_t> wide(int64_t{n_lists} + 1, stream, workspace);
    widen_sizes_kernel<<<grid_for(int64_t{n_lists} + 1, 256), 256, 0, stream.get()>>>(
      index.list_sizes().data_handle(), n_lists, wide.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    size_t tmp_bytes = 0;
    RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(nullptr,
                                                tmp_bytes,
                                                wide.data(),
                                                index.list_offsets().data_handle(),
                                                n_lists + 1,
                                                stream.get()));
    rmm::device_uvector<char> tmp(tmp_bytes, stream, workspace);
    RAFT_CUDA_TRY(cub::DeviceScan::ExclusiveSum(tmp.data(),
                                                tmp_bytes,
                                                wide.data(),
                                                index.list_offsets().data_handle(),
                                                n_lists + 1,
                                                stream.get()));
  }
  raft::copy(index.indices().data_handle(), perm.data(), n_rows, stream);
  RAFT_CUDA_TRY(cudaMemsetAsync(
    index.max_residual_norms().data_handle(), 0, sizeof(float) * n_lists, stream.get()));

  // 4. encode in dataset order, each row's codes and factors written to its position
  rmm::device_uvector<float4> factors0(f16 ? n_rows : 0, stream, big);
  rmm::device_uvector<float> max0(f16 ? int64_t{n_lists} * 4 : 0, stream, workspace);
  if (f16) { RAFT_CUDA_TRY(cudaMemsetAsync(max0.data(), 0, max0.size() * 4, stream.get())); }
  {
    rmm::device_uvector<float> x(batch * padded_dim, stream, big);
    rmm::device_uvector<float> r(batch * padded_dim, stream, big);
    rmm::device_uvector<uint8_t> codes(batch * padded_dim, stream, big);
    rmm::device_uvector<float> qfactors(batch * 3, stream, workspace);
    level_ptrs<uint8_t*> levels{};
    level_ptrs<float4*> factors{};
    for (uint32_t k = 0; k < index.n_levels(); k++) {
      levels.p[k] = index.level_data(k);
      factors.p[k] =
        (k == 0 && f16) ? factors0.data() : reinterpret_cast<float4*>(index.level_factor_data(k));
    }
    for (int64_t first = 0; first < n_rows; first += batch) {
      const int64_t count = std::min(batch, n_rows - first);
      const T* src        = stager.contiguous(first, count);
      gather_rows_kernel<T><<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        src, nullptr, count, dim, padded_dim, cosine, x.data());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      rotate_rows(res, index, x.data(), r.data(), count);
      subtract_centers_kernel<<<grid_for(count * padded_dim, 256, 4), 256, 0, stream.get()>>>(
        r.data(), labels.data() + first, index.rotated_centers().data_handle(), count, padded_dim);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
      // codes only: they do not depend on the centroid, and the factors are the level kernel's
      preprocessing::quantize::rabitq::transform_residuals(
        res,
        index.encoder(),
        raft::make_device_matrix_view<const float, int64_t>(r.data(), count, padded_dim),
        std::nullopt,
        raft::make_device_matrix_view<uint8_t, int64_t>(codes.data(), count, padded_dim),
        raft::make_device_matrix_view<float, int64_t>(qfactors.data(), count, 3));
      pack_levels(res, codes.data(), count, padded_dim, layout, positions.data() + first, levels);
      level_factors_kernel<<<grid_for(count * 32, 256), 256, 0, stream.get()>>>(
        r.data(),
        codes.data(),
        labels.data() + first,
        index.rotated_centers().data_handle(),
        count,
        padded_dim,
        layout,
        l2,
        positions.data() + first,
        factors,
        index.max_residual_norms().data_handle(),
        f16 ? max0.data() : nullptr);
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }
  }

  // 5. fp16 level-0 factors with per-list scales
  if (f16) {
    raft::copy(
      index.level0_factor_scales().data_handle(), max0.data(), int64_t{n_lists} * 4, stream);
    factor_scales_kernel<<<grid_for(int64_t{n_lists} * 4, 256), 256, 0, stream.get()>>>(
      index.level0_factor_scales().data_handle(), int64_t{n_lists} * 4);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    factors_to_half_kernel<<<grid_for(n_rows, 256), 256, 0, stream.get()>>>(
      factors0.data(),
      index.list_offsets().data_handle(),
      n_lists,
      index.level0_factor_scales().data_handle(),
      n_rows,
      index.level0_factors_half().data_handle());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }

  index.set_rotation_error(measure_rotation_error(res, index));
  if (!on_host) {
    index.update_rows(res, raft::make_device_matrix_view<const T, int64_t>(dataset, n_rows, dim));
  }
  raft::resource::sync_stream(res);
  return index;
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
