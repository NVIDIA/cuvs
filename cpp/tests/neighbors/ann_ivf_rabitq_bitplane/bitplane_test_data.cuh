/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>

#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <type_traits>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::test {

/** Gaussian clusters around Gaussian centers: [n_rows, dim], row-major. */
inline auto clustered_data(int64_t n_rows, uint32_t dim, uint32_t n_clusters, uint64_t seed)
  -> std::vector<float>
{
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0f, 1.0f);
  std::vector<float> centers(int64_t{n_clusters} * dim);
  for (auto& c : centers) {
    c = normal(rng);
  }
  std::vector<float> out(n_rows * dim);
  const float spread = 0.35f;
  for (int64_t i = 0; i < n_rows; i++) {
    const uint32_t c = static_cast<uint32_t>(rng() % n_clusters);
    for (uint32_t d = 0; d < dim; d++) {
      out[i * dim + d] = centers[int64_t{c} * dim + d] + spread * normal(rng);
    }
  }
  return out;
}

/** Normalize every row of a row-major [n_rows, dim] matrix in place. */
inline void normalize_rows(std::vector<float>& x, int64_t n_rows, uint32_t dim)
{
  for (int64_t i = 0; i < n_rows; i++) {
    double s = 0;
    for (uint32_t d = 0; d < dim; d++) {
      s += double(x[i * dim + d]) * x[i * dim + d];
    }
    const float inv = s > 0 ? static_cast<float>(1.0 / std::sqrt(s)) : 0.0f;
    for (uint32_t d = 0; d < dim; d++) {
      x[i * dim + d] *= inv;
    }
  }
}

/** Copy a row-major [n_rows, dim] host matrix to the device. */
template <typename T>
auto to_device(raft::resources const& res, const std::vector<T>& h, int64_t n_rows, int64_t dim)
  -> raft::device_matrix<T, int64_t>
{
  auto d = raft::make_device_matrix<T, int64_t>(res, n_rows, dim);
  raft::copy(d.data_handle(), h.data(), n_rows * dim, raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return d;
}

/** Copy a host vector to the device. */
template <typename T>
auto to_device(raft::resources const& res, const std::vector<T>& h)
  -> raft::device_vector<T, int64_t>
{
  auto d = raft::make_device_vector<T, int64_t>(res, static_cast<int64_t>(h.size()));
  raft::copy(d.data_handle(), h.data(), h.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return d;
}

/** Copy any contiguous device mdspan to a host vector. */
template <typename View>
auto to_host(raft::resources const& res, const View& v)
  -> std::vector<std::remove_cv_t<typename View::element_type>>
{
  std::vector<std::remove_cv_t<typename View::element_type>> h(v.size());
  raft::copy(h.data(), v.data_handle(), v.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return h;
}

/** The codes of level `k` of an index, [n_rows, level_row_bytes(k)] on the host. */
template <typename T>
auto level_to_host(raft::resources const& res, const bitplane_index<T, int64_t>& index, uint32_t k)
  -> std::vector<uint8_t>
{
  std::vector<uint8_t> h(index.size() * index.level_row_bytes(k));
  raft::copy(h.data(), index.level_data(k), h.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return h;
}

/** The fp32 factors of level `k` [n_rows, 4] on the host (decoded for fp16 level-0 factors). */
template <typename T>
auto factors_to_host(raft::resources const& res,
                     const bitplane_index<T, int64_t>& index,
                     uint32_t k) -> std::vector<float>
{
  std::vector<float> h(index.size() * 4);
  if (index.level_factor_data(k) != nullptr) {
    raft::copy(
      h.data(), index.level_factor_data(k), h.size(), raft::resource::get_cuda_stream(res));
    raft::resource::sync_stream(res);
    return h;
  }
  const auto hf      = to_host(res, index.level0_factors_half());
  const auto scales  = to_host(res, index.level0_factor_scales());
  const auto offsets = to_host(res, index.list_offsets());
  for (uint32_t l = 0; l < index.n_lists(); l++) {
    for (int64_t pos = offsets[l]; pos < offsets[l + 1]; pos++) {
      for (int j = 0; j < 4; j++) {
        h[pos * 4 + j] = __half2float(hf[pos * 4 + j]) * scales[l * 4 + j];
      }
    }
  }
  return h;
}

/** The bit patterns of fp16 values, for bitwise comparison. */
inline auto half_bits(const std::vector<half>& v) -> std::vector<uint16_t>
{
  std::vector<uint16_t> out(v.size());
  std::memcpy(out.data(), v.data(), v.size() * sizeof(uint16_t));
  return out;
}

/** Value of dimension `d` of row `r` of a `b`-bit level (a little-endian bit stream per row). */
inline auto level_value(
  const std::vector<uint8_t>& level, int64_t r, int64_t rb, uint32_t d, uint32_t b) -> uint32_t
{
  const uint64_t bit = uint64_t{d} * b;
  const int64_t byte = r * rb + int64_t(bit / 8);
  uint32_t w         = level[byte];
  if (int64_t(bit / 8) + 1 < rb) { w |= uint32_t(level[byte + 1]) << 8; }
  return (w >> (bit % 8)) & ((1u << b) - 1u);
}

}  // namespace cuvs::neighbors::ivf_rabitq::test
