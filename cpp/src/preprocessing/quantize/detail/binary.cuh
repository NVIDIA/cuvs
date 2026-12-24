/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cub/device/device_segmented_sort.cuh>
#include <cuda/iterator>
#include <cuvs/preprocessing/quantize/binary.hpp>
#include <raft/core/copy.cuh>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/operators.hpp>
#include <raft/linalg/map.cuh>
#include <raft/linalg/transpose.cuh>
#include <raft/matrix/init.cuh>
#include <raft/matrix/sample_rows.cuh>
#include <raft/random/rng.cuh>
#include <raft/random/sample_without_replacement.cuh>
#include <raft/stats/mean.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <limits>

namespace cuvs::preprocessing::quantize::binary::detail {

template <class T>
_RAFT_HOST_DEVICE bool is_positive(const T& a)
{
  return a > 0;
}

template <>
_RAFT_HOST_DEVICE bool is_positive<half>(const half& a)
{
  return is_positive(static_cast<float>(a));
}

template <class T, class pack_t>
RAFT_KERNEL binary_quantization_kernel(const T* const in_ptr,
                                       const uint32_t ldi,
                                       const T* const threshold_ptr,
                                       const size_t dataset_size,
                                       const uint32_t dataset_dim,
                                       pack_t* const out_ptr,
                                       const uint32_t ldo)
{
  using ballot_t = decltype(__ballot_sync(raft::warp_full_mask(), false));

  constexpr uint32_t bits_per_pack    = sizeof(pack_t) * 8;
  constexpr uint32_t packs_per_ballot = raft::WarpSize / bits_per_pack;
  static_assert(raft::WarpSize == std::numeric_limits<ballot_t>::digits);
  static_assert(raft::WarpSize % bits_per_pack == 0);
  const auto output_dim = raft::div_rounding_up_safe(dataset_dim, bits_per_pack);

  const auto vector_id =
    size_t{blockIdx.x} * (blockDim.x / raft::WarpSize) + threadIdx.x / raft::WarpSize;
  if (vector_id >= dataset_size) { return; }

  const auto lane_id = threadIdx.x % raft::WarpSize;
  for (uint32_t out_base = 0; out_base < output_dim; out_base += raft::WarpSize) {
    // Each warp produces up to 32 output elements per iteration.
    // Lane 0 - 3 share uint32 of bytes 0 - 3
    // Lane 4 - 7 share uint32 of bytes 4 - 7
    // ...
    // Lane 28-31 share uint32 of bytes 28-31
    ballot_t lane_ballot = 0;

    for (uint32_t round = 0; round < bits_per_pack; ++round) {
      // Inner loop: each iteration processes 32 consecutive columns, one lane for each column
      const auto j  = out_base * bits_per_pack + round * raft::WarpSize + lane_id;
      bool positive = false;
      if (j < dataset_dim) {
        auto v = in_ptr[vector_id * ldi + j];
        if (threshold_ptr != nullptr) { v -= threshold_ptr[j]; }
        positive = is_positive(v);
      }
      // 32 bits are synced across all lanes. Out-of-range lanes still participate, but vote zero.
      // Ballot result are stored into register value of relevant lanes (ie. 0-3, then 4-7, ...)
      const auto ballot = __ballot_sync(raft::warp_full_mask(), positive);
      if (round == lane_id / packs_per_ballot) { lane_ballot = ballot; }
    }

    // Shift bits to extract lane bitstring then perform coalesce write
    const auto out_j = out_base + lane_id;
    if (out_j < output_dim) {
      out_ptr[vector_id * ldo + out_j] =
        static_cast<pack_t>(lane_ballot >> ((lane_id % packs_per_ballot) * bits_per_pack));
    }
  }
}

RAFT_KERNEL mean_f16_in_f32_kernel_sum(float* const result_ptr,
                                       const half* const src_ptr,
                                       const uint32_t ld,
                                       const uint32_t dataset_dim,
                                       const size_t dataset_size,
                                       const size_t dataset_size_per_cta)
{
  const auto dim_i = threadIdx.x + blockIdx.x * blockDim.x;
  if (dim_i >= dataset_dim) { return; }

  const auto start_dataset_index = blockIdx.y * dataset_size_per_cta;
  const auto end_dataset_index   = std::min((blockIdx.y + 1) * dataset_size_per_cta, dataset_size);

  if (start_dataset_index >= dataset_size) { return; }

  float sum = 0;
  for (size_t dataset_index = start_dataset_index; dataset_index < end_dataset_index;
       dataset_index++) {
    sum += static_cast<float>(src_ptr[dim_i + dataset_index * ld]);
  }
  atomicAdd(result_ptr + dim_i, sum);
}

RAFT_KERNEL mean_f16_in_f32_kernel_div(half* const result_ptr,
                                       const float* const src_ptr,
                                       const uint32_t dataset_dim,
                                       const size_t dataset_size)
{
  const auto dim_i = threadIdx.x + blockIdx.x * blockDim.x;
  if (dim_i >= dataset_dim) { return; }

  result_ptr[dim_i] = src_ptr[dim_i] / dataset_size;
}

void mean_f16_in_f32(raft::resources const& res,
                     half* const result_ptr,
                     const half* const src_ptr,
                     const uint32_t ld,
                     const uint32_t dataset_dim,
                     const size_t dataset_size,
                     cudaStream_t cuda_stream)
{
  auto mr = raft::resource::get_workspace_resource_ref(res);
  auto f32_result_vec =
    raft::make_device_mdarray<float, int64_t>(res, mr, raft::make_extents<int64_t>(dataset_dim));
  raft::matrix::fill(res, f32_result_vec.view(), float(0));

  constexpr uint32_t dataset_size_per_cta = 2048;
  constexpr uint32_t block_size           = 256;
  const dim3 grid_size(raft::div_rounding_up_safe<size_t>(dataset_dim, block_size),
                       raft::div_rounding_up_safe<size_t>(dataset_size, dataset_size_per_cta));
  mean_f16_in_f32_kernel_sum<<<grid_size, block_size, 0, cuda_stream>>>(
    f32_result_vec.data_handle(), src_ptr, ld, dataset_dim, dataset_size, dataset_size_per_cta);
  mean_f16_in_f32_kernel_div<<<grid_size.x, block_size, 0, cuda_stream>>>(
    result_ptr, f32_result_vec.data_handle(), dataset_dim, dataset_size);
}

struct segment_offset_op {
  int64_t stride;
  _RAFT_HOST_DEVICE auto operator()(int64_t i) const noexcept -> int64_t { return i * stride; }
};

template <typename T>
auto train(raft::resources const& res,
           const cuvs::preprocessing::quantize::binary::params& params,
           raft::device_matrix_view<const T, int64_t> dataset)
  -> cuvs::preprocessing::quantize::binary::quantizer<T>
{
  using quantizer_t          = cuvs::preprocessing::quantize::binary::quantizer<T>;
  const size_t dataset_size  = dataset.extent(0);
  const uint32_t dataset_dim = dataset.extent(1);
  if (params.threshold == cuvs::preprocessing::quantize::binary::bit_threshold::zero) {
    return quantizer_t(dataset_dim);
  }

  auto threshold_vec = raft::make_device_vector<T, int64_t>(res, dataset_dim);
  auto threshold_ptr = threshold_vec.data_handle();

  if (params.threshold == cuvs::preprocessing::quantize::binary::bit_threshold::mean) {
    // stats::mean does not support F16
    if constexpr (!std::is_same_v<T, half>) {
      raft::stats::mean(
        res, dataset, raft::make_device_vector_view<T, int64_t>(threshold_ptr, dataset_dim), false);
    } else {
      // Use a custom CUDA kernel because 1) raft::stats::mean does not support f16 and 2) it is
      // better to use f32 in accumulation data type for a large dataset.
      mean_f16_in_f32(res,
                      threshold_ptr,
                      dataset.data_handle(),
                      dataset_dim,
                      dataset_dim,
                      dataset_size,
                      raft::resource::get_cuda_stream(res).get());
    }
  } else if (params.threshold ==
             cuvs::preprocessing::quantize::binary::bit_threshold::sampling_median) {
    RAFT_EXPECTS(params.sampling_ratio > 0 && params.sampling_ratio <= 1,
                 "The sampling ratio must be within the range (0, 1].");
    // Make the number of samples odd so that the median is calculated by only sort and memcpy
    const size_t num_samples =
      std::max(
        raft::div_rounding_up_safe(static_cast<size_t>(dataset_size * params.sampling_ratio), 2lu) *
          2lu,
        2lu) -
      1;
    const size_t data_size_per_vector = sizeof(T) * dataset_dim * 2;
    const uint32_t max_dim_chunk =
      std::min(std::max(1lu, raft::resource::get_workspace_free_bytes(res) / data_size_per_vector),
               static_cast<std::size_t>(dataset_dim));

    raft::random::RngState rng(29837lu);
    auto mr                    = raft::resource::get_workspace_resource_ref(res);
    auto sampled_dataset_chunk = raft::make_device_mdarray<T, int64_t>(
      res, mr, raft::make_extents<int64_t>(num_samples, max_dim_chunk));
    auto transposed_sampled_dataset_chunk = raft::make_device_mdarray<T, int64_t>(
      res, mr, raft::make_extents<int64_t>(max_dim_chunk, num_samples));
    for (uint32_t dim_offset = 0; dim_offset < dataset_dim; dim_offset += max_dim_chunk) {
      const auto dim_chunk = std::min(max_dim_chunk, dataset_dim - dim_offset);

      auto sampled_view =
        raft::make_device_matrix_view<T, int64_t>(sampled_dataset_chunk.data_handle(),
                                                  static_cast<int64_t>(num_samples),
                                                  static_cast<int64_t>(dim_chunk));
      raft::matrix::sample_rows(
        res,
        rng,
        raft::make_device_strided_matrix_view<const T, int64_t>(
          dataset.data_handle() + dim_offset, dataset_size, dim_chunk, dataset_dim),
        sampled_view);
      auto transposed_sampled_view = raft::make_device_matrix_view<T, int64_t>(
        transposed_sampled_dataset_chunk.data_handle(), dim_chunk, num_samples);
      raft::linalg::transpose(res, sampled_view, transposed_sampled_view);

      // Sort all sampled columns in one stream-ordered segmented sort rather than one default-
      // stream thrust::sort per dimension.
      const auto stream    = raft::resource::get_cuda_stream(res);
      const auto num_items = static_cast<int64_t>(dim_chunk) * static_cast<int64_t>(num_samples);
      auto segment_offsets = cuda::transform_iterator(
        cuda::counting_iterator<int64_t>(0), segment_offset_op{static_cast<int64_t>(num_samples)});
      size_t sort_ws_bytes = 0;
      RAFT_CUDA_TRY(
        cub::DeviceSegmentedSort::SortKeys(nullptr,
                                           sort_ws_bytes,
                                           transposed_sampled_dataset_chunk.data_handle(),
                                           sampled_dataset_chunk.data_handle(),
                                           num_items,
                                           static_cast<int64_t>(dim_chunk),
                                           segment_offsets,
                                           segment_offsets + 1,
                                           stream.value()));
      auto sort_ws = raft::make_device_mdarray<char, int64_t>(
        res, mr, raft::make_extents<int64_t>(std::max<size_t>(sort_ws_bytes, 1)));
      RAFT_CUDA_TRY(
        cub::DeviceSegmentedSort::SortKeys(sort_ws.data_handle(),
                                           sort_ws_bytes,
                                           transposed_sampled_dataset_chunk.data_handle(),
                                           sampled_dataset_chunk.data_handle(),
                                           num_items,
                                           static_cast<int64_t>(dim_chunk),
                                           segment_offsets,
                                           segment_offsets + 1,
                                           stream.value()));

      raft::copy_matrix(threshold_ptr + dim_offset,
                        size_t(1),
                        sampled_dataset_chunk.data_handle() + (num_samples - 1) / 2,
                        num_samples,
                        size_t(1),
                        dim_chunk,
                        stream);
    }
  }
  return quantizer_t(std::move(threshold_vec));
}

template <typename T>
auto train(raft::resources const& res,
           const cuvs::preprocessing::quantize::binary::params& params,
           raft::host_matrix_view<const T, int64_t> dataset)
  -> cuvs::preprocessing::quantize::binary::quantizer<T>
{
  using quantizer_t          = cuvs::preprocessing::quantize::binary::quantizer<T>;
  const uint32_t dataset_dim = dataset.extent(1);
  const size_t dataset_size  = dataset.extent(0);
  if (params.threshold == cuvs::preprocessing::quantize::binary::bit_threshold::zero) {
    return quantizer_t(dataset_dim);
  }

  auto device_threshold = raft::make_device_vector<T, int64_t>(res, dataset_dim);

  using compute_t = std::conditional_t<std::is_same_v<half, T>, float, T>;
  std::vector<compute_t> host_threshold_vec(dataset_dim);
  auto threshold_ptr = host_threshold_vec.data();

  if (params.threshold == cuvs::preprocessing::quantize::binary::bit_threshold::mean) {
    for (uint32_t j = 0; j < dataset_dim; j++) {
      threshold_ptr[j] = 0;
    }
#pragma omp parallel for reduction(+ : threshold_ptr[ : dataset_dim])
    for (size_t i = 0; i < dataset_size; i++) {
      for (uint32_t j = 0; j < dataset_dim; j++) {
        threshold_ptr[j] += static_cast<compute_t>(dataset.data_handle()[i * dataset_dim + j]);
      }
    }
    for (uint32_t j = 0; j < dataset_dim; j++) {
      threshold_ptr[j] /= dataset_size;
    }
  } else if (params.threshold ==
             cuvs::preprocessing::quantize::binary::bit_threshold::sampling_median) {
    RAFT_EXPECTS(params.sampling_ratio > 0 && params.sampling_ratio <= 1,
                 "The sampling ratio must be within the range (0, 1].");

    // Make the number of samples odd so that the median is calculated by only sort and memcpy
    const size_t num_samples =
      std::max(
        raft::div_rounding_up_safe(static_cast<size_t>(dataset_size * params.sampling_ratio), 2lu) *
          2lu,
        2lu) -
      1;

    // Calculate stride
    size_t stride_prime_list[] = {611323lu, 611333lu, 611389lu, 611393};
    uint32_t prime_i           = 0;
    while (dataset_size % stride_prime_list[prime_i] == 0) {
      prime_i++;
    }
    const auto stride = stride_prime_list[prime_i];

    // Transposed
    auto sampled_dataset = raft::make_host_matrix<compute_t, int64_t>(dataset_dim, num_samples);
#pragma omp parallel for
    for (size_t out_i = 0; out_i < num_samples; out_i++) {
      const auto in_i = (out_i * stride) % dataset_size;
      for (uint32_t j = 0; j < dataset_dim; j++) {
        sampled_dataset.data_handle()[j * num_samples + out_i] =
          static_cast<compute_t>(dataset.data_handle()[in_i * dataset_dim + j]);
      }
    }

#pragma omp parallel for
    for (uint32_t j = 0; j < dataset_dim; j++) {
      auto start_ptr = sampled_dataset.data_handle() + j * num_samples;
      std::sort(start_ptr, start_ptr + num_samples);
      threshold_ptr[j] = start_ptr[(num_samples - 1) / 2];
    }
  }

  if constexpr (std::is_same_v<T, compute_t>) {
    raft::copy(res,
               raft::make_device_vector_view(device_threshold.data_handle(), (int64_t)dataset_dim),
               raft::make_host_vector_view<const compute_t>(host_threshold_vec.data(),
                                                            (int64_t)dataset_dim));
  } else {
    auto mr         = raft::resource::get_workspace_resource_ref(res);
    auto casted_vec = raft::make_device_mdarray<compute_t, int64_t>(
      res, mr, raft::make_extents<int64_t>(dataset_dim));
    raft::copy(res,
               casted_vec.view(),
               raft::make_host_vector_view<const compute_t>(host_threshold_vec.data(),
                                                            (int64_t)dataset_dim));
    raft::linalg::map(
      res, device_threshold.view(), raft::cast_op<T>{}, raft::make_const_mdspan(casted_vec.view()));
  }
  return quantizer_t(std::move(device_threshold));
}

template <typename T, typename QuantI>
void transform(raft::resources const& res,
               const cuvs::preprocessing::quantize::binary::quantizer<T>& quantizer,
               raft::device_matrix_view<const T, int64_t> dataset,
               raft::device_matrix_view<QuantI, int64_t> out)
{
  cudaStream_t stream            = raft::resource::get_cuda_stream(res).get();
  const uint32_t bits_per_pack   = sizeof(QuantI) * 8;
  const uint32_t dataset_dim     = dataset.extent(1);
  const uint32_t out_dim         = out.extent(1);
  const size_t dataset_size      = dataset.extent(0);
  const size_t out_dataset_size  = out.extent(0);
  const uint32_t minimul_out_dim = raft::div_rounding_up_safe(dataset_dim, bits_per_pack);
  RAFT_EXPECTS(out_dim >= minimul_out_dim,
               "The quantized dataset dimension must be larger or equal to "
               "%u but is %u passed",
               minimul_out_dim,
               out_dim);
  RAFT_EXPECTS(out_dataset_size >= dataset_size,
               "The quantized dataset size must be larger or equal to "
               "the input dataset size (%lu) but is %lu passed",
               dataset_size,
               out_dataset_size);
  const T* threshold_ptr = nullptr;
  if (const auto* threshold = std::get_if<1>(&quantizer.value)) {
    threshold_ptr = threshold->data_handle();
  }

  constexpr uint32_t block_size   = 256;
  constexpr uint32_t vecs_per_cta = block_size / raft::WarpSize;
  const auto grid_size =
    raft::div_rounding_up_safe(dataset_size, static_cast<size_t>(vecs_per_cta));

  raft::launch_kernel(res,
                      grid_size,
                      block_size,
                      binary_quantization_kernel<T, QuantI>,
                      dataset.data_handle(),
                      dataset.stride(0),
                      threshold_ptr,
                      dataset_size,
                      dataset_dim,
                      out.data_handle(),
                      out.stride(0));
}

template <typename T, typename QuantI>
void transform(raft::resources const& res,
               const cuvs::preprocessing::quantize::binary::quantizer<T>& quantizer,
               raft::host_matrix_view<const T, int64_t> dataset,
               raft::host_matrix_view<QuantI, int64_t> out)
{
  const uint32_t bits_per_pack   = sizeof(QuantI) * 8;
  const uint32_t dataset_dim     = dataset.extent(1);
  const uint32_t out_dim         = out.extent(1);
  const size_t dataset_size      = dataset.extent(0);
  const size_t out_dataset_size  = out.extent(0);
  const uint32_t minimul_out_dim = raft::div_rounding_up_safe(dataset_dim, bits_per_pack);
  RAFT_EXPECTS(out_dim >= minimul_out_dim,
               "The quantized dataset dimension must be larger or equal to "
               "%u but is %u passed",
               minimul_out_dim,
               out_dim);
  RAFT_EXPECTS(out_dataset_size >= dataset_size,
               "The quantized dataset size must be larger or equal to "
               "the input dataset size (%lu) but is %lu passed",
               dataset_size,
               out_dataset_size);

  using compute_t          = std::conditional_t<std::is_same_v<half, T>, float, T>;
  auto threshold_vec       = raft::make_host_vector<compute_t, int64_t>(0);
  compute_t* threshold_ptr = nullptr;

  if (const auto* device_threshold = std::get_if<1>(&quantizer.value)) {
    threshold_vec = raft::make_host_vector<compute_t, int64_t>(dataset_dim);
    threshold_ptr = threshold_vec.data_handle();

    if constexpr (std::is_same_v<compute_t, T>) {
      raft::copy(res,
                 raft::make_host_vector_view(threshold_ptr, (int64_t)dataset_dim),
                 raft::make_device_vector_view<const T>(device_threshold->data_handle(),
                                                        (int64_t)dataset_dim));
    } else {
      auto mr         = raft::resource::get_workspace_resource_ref(res);
      auto casted_vec = raft::make_device_mdarray<float, int64_t>(
        res, mr, raft::make_extents<int64_t>(dataset_dim));
      raft::linalg::map(res,
                        casted_vec.view(),
                        raft::cast_op<compute_t>{},
                        raft::make_const_mdspan(device_threshold->view()));
      raft::copy(
        res,
        raft::make_host_vector_view(threshold_ptr, (int64_t)dataset_dim),
        raft::make_device_vector_view<const float>(casted_vec.data_handle(), (int64_t)dataset_dim));
    }
    // Populate the threshold_ptr on the host side before the host parallel loop.
    raft::resource::sync_stream(res);
  }

#pragma omp parallel for collapse(2)
  for (size_t i = 0; i < dataset_size; ++i) {
    for (uint32_t out_j = 0; out_j < out_dim; ++out_j) {
      if (out_j >= minimul_out_dim) {
        out(i, out_j) = 0;
        continue;
      }
      QuantI pack = 0;
      for (uint32_t pack_j = 0; pack_j < bits_per_pack; ++pack_j) {
        const uint32_t in_j = out_j * bits_per_pack + pack_j;
        if (in_j < dataset_dim) {
          if (threshold_ptr == nullptr) {
            if (is_positive(dataset(i, in_j))) { pack |= (1u << pack_j); }
          } else {
            if (is_positive(static_cast<compute_t>(dataset(i, in_j)) - threshold_ptr[in_j])) {
              pack |= (1u << pack_j);
            }
          }
        }
      }
      out(i, out_j) = pack;
    }
  }
}
}  // namespace cuvs::preprocessing::quantize::binary::detail
