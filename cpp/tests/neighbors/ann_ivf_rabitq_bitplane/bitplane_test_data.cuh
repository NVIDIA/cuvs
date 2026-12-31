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

#include <algorithm>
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

/** The array of level `k` of an index (`level_bytes(k)` bytes: codes, or records) on the host. */
template <typename T>
auto level_array_to_host(raft::resources const& res,
                         const bitplane_index<T, int64_t>& index,
                         uint32_t k) -> std::vector<uint8_t>
{
  std::vector<uint8_t> h(index.level_bytes(k));
  raft::copy(h.data(), index.level_data(k), h.size(), raft::resource::get_cuda_stream(res));
  raft::resource::sync_stream(res);
  return h;
}

/** The codes of level `k` of an index, [n_rows, level_row_bytes(k)] on the host. */
template <typename T>
auto level_to_host(raft::resources const& res, const bitplane_index<T, int64_t>& index, uint32_t k)
  -> std::vector<uint8_t>
{
  const auto a     = level_array_to_host(res, index, k);
  const int64_t rb = index.level_row_bytes(k);
  std::vector<uint8_t> h(index.size() * rb);
  for (int64_t pos = 0; pos < index.size(); pos++) {
    // a row, or a record, starts with its codes
    const auto* row = a.data() + index.level_row_offset(k, pos);
    std::copy(row, row + rb, h.begin() + pos * rb);
  }
  return h;
}

/**
 * A copy of `a` with its refine levels' records in `layout` and `device_levels` levels in device
 * memory (the rest in pinned host memory), through the public accessors: the same codes, factors,
 * lists and rotation, and the same attached device rows (in the same order).
 */
template <typename T>
auto relayout(raft::resources const& res,
              const bitplane_index<T, int64_t>& a,
              record_layout layout,
              uint32_t device_levels) -> bitplane_index<T, int64_t>
{
  auto stream = raft::resource::get_cuda_stream(res);
  bitplane_index<T, int64_t> b(res,
                               a.metric(),
                               a.size(),
                               a.dim(),
                               a.n_lists(),
                               a.level_bits(),
                               a.rotation(),
                               a.level0_factor_dtype(),
                               device_levels,
                               a.id_map_placement(),
                               layout);
  auto copy = [&](auto* dst, const auto* src, int64_t n) {
    if (n > 0) { raft::copy(dst, src, n, stream); }
  };
  copy(b.centers().data_handle(), a.centers().data_handle(), a.centers().size());
  copy(b.center_norms().data_handle(), a.center_norms().data_handle(), a.center_norms().size());
  copy(b.rotated_centers().data_handle(),
       a.rotated_centers().data_handle(),
       a.rotated_centers().size());
  copy(b.list_offsets().data_handle(), a.list_offsets().data_handle(), a.list_offsets().size());
  copy(b.list_sizes().data_handle(), a.list_sizes().data_handle(), a.list_sizes().size());
  copy(b.max_residual_norms().data_handle(),
       a.max_residual_norms().data_handle(),
       a.max_residual_norms().size());
  copy(b.indices().data_handle(), a.indices().data_handle(), a.size());
  copy(b.level_data(0), a.level_data(0), a.level_bytes(0));
  copy(b.level0_factor_data(), a.level0_factor_data(), a.level0_factor_data() ? a.size() * 4 : 0);
  copy(b.level0_factors_half().data_handle(),
       a.level0_factors_half().data_handle(),
       a.level0_factors_half().size());
  copy(b.level0_factor_scales().data_handle(),
       a.level0_factor_scales().data_handle(),
       a.level0_factor_scales().size());
  if (a.rotation() == rotation_kind::haar) {
    copy(b.rotation_matrix().data_handle(),
         a.rotation_matrix().data_handle(),
         a.rotation_matrix().size());
  } else {
    auto& r      = b.fht_rotator();
    r.kind       = a.fht_rotator().kind;
    r.padded_dim = a.fht_rotator().padded_dim;
    r.flip_bits = raft::make_device_vector<uint8_t, int64_t>(res, a.fht_rotator().flip_bits.size());
    copy(r.flip_bits.data_handle(),
         a.fht_rotator().flip_bits.data_handle(),
         a.fht_rotator().flip_bits.size());
  }
  b.set_encoder(a.encoder());
  b.set_rotation_error(a.rotation_error());
  b.set_row_fingerprint(a.row_fingerprint());
  for (uint32_t k = 1; k < a.n_levels(); k++) {
    // a record's codes and factors, the bytes before its padding
    const int64_t used = (a.level_row_bytes(k) + 15) / 16 * 16 + 16;
    const auto from    = level_array_to_host(res, a, k);
    std::vector<uint8_t> to(b.level_bytes(k), 0);
    for (int64_t pos = 0; pos < a.size(); pos++) {
      std::memcpy(
        to.data() + b.level_row_offset(k, pos), from.data() + a.level_row_offset(k, pos), used);
    }
    copy(b.level_data(k), to.data(), int64_t(to.size()));
  }
  if (a.rows().has_value()) { b.update_rows(res, *a.rows(), a.rows_order()); }
  raft::resource::sync_stream(res);
  return b;
}

/** Every level's codes of an index, concatenated in level order (the code packer's layout). */
template <typename T>
auto packed_levels(raft::resources const& res, const bitplane_index<T, int64_t>& index)
  -> std::vector<uint8_t>
{
  std::vector<uint8_t> h;
  for (uint32_t k = 0; k < index.n_levels(); k++) {
    const auto l = level_to_host(res, index, k);
    h.insert(h.end(), l.begin(), l.end());
  }
  return h;
}

/** The fp32 factors of level `k` [n_rows, 4] on the host (decoded for fp16 level-0 factors). */
template <typename T>
auto factors_to_host(raft::resources const& res,
                     const bitplane_index<T, int64_t>& index,
                     uint32_t k) -> std::vector<float>
{
  std::vector<float> h(index.size() * 4);
  if (k > 0) {
    const auto a = level_array_to_host(res, index, k);
    // a record holds the level's factors after its codes, at the next multiple of 16 bytes
    const int64_t at = (index.level_row_bytes(k) + 15) / 16 * 16;
    for (int64_t pos = 0; pos < index.size(); pos++) {
      std::memcpy(h.data() + pos * 4, a.data() + index.level_row_offset(k, pos) + at, 16);
    }
    return h;
  }
  if (index.level0_factor_data() != nullptr) {
    raft::copy(
      h.data(), index.level0_factor_data(), h.size(), raft::resource::get_cuda_stream(res));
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
