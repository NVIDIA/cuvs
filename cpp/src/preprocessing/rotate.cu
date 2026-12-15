/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//
// Rotator state generation and launchers — matmul and fht_kac.
// The random orthogonal matrix comes from the preprocessing helper that
// IVF-PQ uses too.
//

#include "detail/rotation/fht.cuh"
#include "detail/rotation/rotator.cuh"
#include "detail/rotation_matrix.cuh"

#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_properties.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cuda_dev_essentials.cuh>
#include <raft/util/cuda_rt_essentials.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

namespace cuvs::preprocessing::rotation::detail {

namespace {

/// Derive the FHT segment width from the padded rotation width, not the input
/// pitch, so padding does not change the transform. The padded width is at
/// least 32, keeping log_dim within the dispatcher's supported range.
struct fht_kac_derived {
  int64_t trunc_dim;
  int log_dim;
  float fac;
};

inline fht_kac_derived derive_fht_kac(int64_t D)
{
  const int64_t bottom_log = raft::log2(D);
  const int64_t trunc_dim  = int64_t{1} << bottom_log;
  return fht_kac_derived{
    trunc_dim, static_cast<int>(bottom_log), 1.0f / std::sqrt(static_cast<float>(trunc_dim))};
}

}  // namespace

// ---------------------------------------------------------------------------
// Sizes
// ---------------------------------------------------------------------------

int64_t padded_dim(int64_t dim) { return raft::alignTo(dim, int64_t{32}); }

int64_t flip_bytes(int64_t D) { return 4 * D / 8; }

// ---------------------------------------------------------------------------
// State generation
// ---------------------------------------------------------------------------

void init_state_matmul(raft::resources const& res,
                       uint64_t seed,
                       raft::device_matrix_view<float, int64_t, raft::row_major> P_out)
{
  const int64_t D = P_out.extent(0);
  RAFT_EXPECTS(D > 0 && D <= std::numeric_limits<uint16_t>::max(),
               "rotator: matmul padded dimension must be in [1, 65535]");
  cuvs::preprocessing::detail::make_rotation_matrix(res,
                                                    true,
                                                    static_cast<uint32_t>(D),
                                                    static_cast<uint32_t>(D),
                                                    P_out.data_handle(),
                                                    raft::random::RngState(seed));
}

void init_state_fht_kac(cudaStream_t stream,
                        uint64_t seed,
                        raft::device_vector_view<uint8_t, int64_t> flip_out)
{
  RAFT_EXPECTS(flip_out.extent(0) > 0, "rotator: padded dimension must be positive");
  std::vector<uint8_t> h_flip(static_cast<size_t>(flip_out.extent(0)));

  std::mt19937 gen(static_cast<uint32_t>(seed));
  std::uniform_int_distribution<int> dist(0, 255);
  for (auto& b : h_flip)
    b = static_cast<uint8_t>(dist(gen));

  RAFT_CUDA_TRY(cudaMemcpyAsync(
    flip_out.data_handle(), h_flip.data(), h_flip.size(), cudaMemcpyHostToDevice, stream));
  // h_flip is plain host memory and dies with this scope.
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
}

// ---------------------------------------------------------------------------
// Launchers
// ---------------------------------------------------------------------------

void rotate_matmul(raft::resources const& res,
                   raft::device_matrix_view<const float, int64_t, raft::row_major> P,
                   raft::device_matrix_view<const float, int64_t, raft::row_major> in,
                   raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  const int64_t n_rows = in.extent(0);
  const int64_t D      = P.extent(0);
  const int64_t dim    = in.extent(1);
  if (n_rows <= 0) { return; }
  const float alpha = 1.0f;
  const float beta  = 0.0f;
  // Reduce over only the input coordinates: missing columns are implicitly zero.
  // P retains its padded leading dimension; the input pitch is its logical width.
  raft::linalg::gemm(res,
                     true,
                     false,
                     static_cast<int>(D),
                     static_cast<int>(n_rows),
                     static_cast<int>(dim),
                     &alpha,
                     P.data_handle(),
                     static_cast<int>(D),
                     in.data_handle(),
                     static_cast<int>(dim),
                     &beta,
                     out.data_handle(),
                     static_cast<int>(D),
                     raft::resource::get_cuda_stream(res).get());
}

void rotate_fht_kac(cudaStream_t stream,
                    raft::device_vector_view<const uint8_t, int64_t> flip,
                    raft::device_matrix_view<const float, int64_t, raft::row_major> in,
                    raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  const int64_t n_rows = in.extent(0);
  const int64_t D      = flip.extent(0) * 2;  // Four sign-flip passes occupy D/2 bytes.
  const int64_t dim    = in.extent(1);
  if (n_rows <= 0) { return; }
  const auto p = derive_fht_kac(D);
  if (p.trunc_dim == D) {
    const float total_scale = p.fac * p.fac * p.fac * p.fac;
    fht::dispatch_fused_rotate(in.data_handle(),
                               out.data_handle(),
                               flip.data_handle(),
                               static_cast<int>(n_rows),
                               static_cast<int>(dim),
                               p.log_dim,
                               total_scale,
                               stream);
  } else {
    fht::dispatch_fused_rotate_nonpow2(in.data_handle(),
                                       out.data_handle(),
                                       flip.data_handle(),
                                       static_cast<int>(n_rows),
                                       static_cast<int>(dim),
                                       p.log_dim,
                                       static_cast<int>(D),
                                       p.fac,
                                       0.25f,
                                       stream);
  }
}

void rotate(raft::resources const& res,
            rotator_view<const float> rot,
            raft::device_matrix_view<const float, int64_t, raft::row_major> in,
            raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  if (in.extent(0) == 0) { return; }
  if (rot.kind() == rotator_kind::fht_kac) {
    rotate_fht_kac(raft::resource::get_cuda_stream(res).get(), rot.flip_bits(), in, out);
  } else {
    rotate_matmul(res, rot.rotation_matrix(), in, out);
  }
}

void check_rotator(rotator_view<const float> rot)
{
  RAFT_EXPECTS(rot.padded_dim > 0, "rotation: padded rotation width must be positive");
  RAFT_EXPECTS(rot.padded_dim < 65536, "rotation: padded rotation width must be below 65536");
  RAFT_EXPECTS(rot.padded_dim % 32 == 0, "rotation: rotator.padded_dim must be a multiple of 32");
  if (rot.kind() == rotator_kind::matmul) {
    RAFT_EXPECTS(rot.rotation_matrix().extent(0) == rot.padded_dim &&
                   rot.rotation_matrix().extent(1) == rot.padded_dim,
                 "rotation: rotator.rotation_matrix() must be padded_dim x padded_dim");
  } else {
    RAFT_EXPECTS(rot.flip_bits().extent(0) == detail::flip_bytes(rot.padded_dim),
                 "rotation: rotator.flip_bits() must hold flip_bytes(padded_dim) bytes");
  }
}

}  // namespace cuvs::preprocessing::rotation::detail

namespace cuvs::preprocessing::rotation {

namespace {

int64_t checked_padded_dim(int64_t dim)
{
  RAFT_EXPECTS(dim > 0 && dim <= 65504,
               "rotation: logical width must be positive and pad to below 65536");
  return detail::padded_dim(dim);
}

bool fht_supported(raft::resources const& res, int64_t width)
{
  // Construction must support the cooperative path used for small batches,
  // even when a larger batch could use a warp kernel with less shared memory.
  const auto p = detail::derive_fht_kac(width);
  const size_t shared_bytes =
    p.trunc_dim == width
      ? (detail::fht::coop_log_threads(p.log_dim) > 5 ? width * sizeof(float) : 0)
      : (width + p.trunc_dim) * sizeof(float) + detail::flip_bytes(width);
  auto const& prop = raft::resource::get_device_properties(res);
  return shared_bytes <= std::max(prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin);
}

rotator<float>::state_type make_state(raft::resources const& res,
                                      int64_t width,
                                      rotator_kind kind,
                                      uint64_t seed)
{
  RAFT_EXPECTS(kind == rotator_kind::matmul || kind == rotator_kind::fht_kac,
               "rotation: unsupported rotator kind");
  if (kind == rotator_kind::matmul) {
    auto matrix = raft::make_device_matrix<float, int64_t, raft::row_major>(res, width, width);
    detail::init_state_matmul(res, seed, matrix.view());
    return matrix;
  }
  RAFT_EXPECTS(fht_supported(res, width),
               "rotation: FHT shared-memory requirement exceeds the device limit");
  auto flip = raft::make_device_vector<uint8_t, int64_t>(res, detail::flip_bytes(width));
  detail::init_state_fht_kac(raft::resource::get_cuda_stream(res).get(), seed, flip.view());
  return flip;
}

}  // namespace

template <typename T>
rotator<T>::rotator(raft::resources const& res, int64_t dim, rotator_kind kind, uint64_t seed)
  : padded_dim(checked_padded_dim(dim)), state(make_state(res, padded_dim, kind, seed))
{
}

template <typename T>
rotator<T>::rotator(raft::resources const& res, int64_t dim, uint64_t seed)
  : rotator(
      res,
      dim,
      fht_supported(res, checked_padded_dim(dim)) ? rotator_kind::fht_kac : rotator_kind::matmul,
      seed)
{
}

template <typename T>
rotator<T>::rotator(raft::resources const& res, state_type input_state)
  : padded_dim(0), state(std::move(input_state))
{
  if (kind() == rotator_kind::matmul) {
    padded_dim = rotation_matrix().extent(0);
  } else {
    const auto bytes = flip_bits().extent(0);
    RAFT_EXPECTS(bytes > 0 && bytes <= 65504 / 2, "rotation: invalid flip-bit buffer length");
    padded_dim = bytes * 2;
  }
  detail::check_rotator(view());
  RAFT_EXPECTS(kind() != rotator_kind::fht_kac || fht_supported(res, padded_dim),
               "rotation: FHT shared-memory requirement exceeds the device limit");
}

template CUVS_EXPORT rotator<float>::rotator(raft::resources const&,
                                             int64_t,
                                             rotator_kind,
                                             uint64_t);
template CUVS_EXPORT rotator<float>::rotator(raft::resources const&, int64_t, uint64_t);
template CUVS_EXPORT rotator<float>::rotator(raft::resources const&, rotator<float>::state_type);

void rotate(raft::resources const& res,
            rotator_view<const float> rotator,
            raft::device_matrix_view<const float, int64_t, raft::row_major> in,
            raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  detail::check_rotator(rotator);
  const int64_t n_rows = in.extent(0);
  RAFT_EXPECTS(n_rows >= 0 && n_rows <= std::numeric_limits<int>::max(),
               "rotation::rotate: row count must fit in int");
  RAFT_EXPECTS(out.extent(0) == n_rows,
               "rotation::rotate: in and out must have the same row count");
  RAFT_EXPECTS(in.extent(1) > 0 && in.extent(1) <= rotator.padded_dim,
               "rotation::rotate: input width must be in [1, rotator.padded_dim]");
  RAFT_EXPECTS(out.extent(1) == rotator.padded_dim,
               "rotation::rotate: output width must equal rotator.padded_dim");
  if (n_rows == 0) { return; }
  const auto input_begin  = reinterpret_cast<uintptr_t>(in.data_handle());
  const auto output_begin = reinterpret_cast<uintptr_t>(out.data_handle());
  const auto input_bytes  = static_cast<uint64_t>(in.size()) * sizeof(float);
  const auto output_bytes = static_cast<uint64_t>(out.size()) * sizeof(float);
  const bool disjoint     = input_begin <= output_begin ? output_begin - input_begin >= input_bytes
                                                        : input_begin - output_begin >= output_bytes;
  RAFT_EXPECTS(
    disjoint || (input_begin == output_begin && in.extent(1) == rotator.padded_dim &&
                 detail::supports_inplace_rotate(rotator)),
    "rotation::rotate: overlapping views require exact in-place, already-padded input and "
    "rotator_kind::fht_kac");
  detail::rotate(res, rotator, in, out);
}

}  // namespace cuvs::preprocessing::rotation
