/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "common.cuh"
#include "fixed_order_gemm.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/qr.cuh>
#include <raft/random/rng.cuh>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

inline auto grid_for(int64_t n, int block, int64_t per_thread = 1) -> int
{
  return static_cast<int>(
    std::clamp<int64_t>((n + block * per_thread - 1) / (block * per_thread), 1, 65536));
}

/** Column j of the column-major Q times sign(R[j, j]); converted to float. */
RAFT_KERNEL haar_sign_fix_kernel(const double* __restrict__ q,
                                 const double* __restrict__ r,
                                 int64_t n,
                                 float* __restrict__ out)
{
  const int64_t total = n * n;
  for (int64_t e = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; e < total;
       e += int64_t{gridDim.x} * blockDim.x) {
    const int64_t col = e / n;
    const double s    = r[col * n + col] < 0.0 ? -1.0 : 1.0;
    out[e]            = static_cast<float>(q[e] * s);
  }
}

/**
 * A Haar-random orthogonal matrix [n, n], row-major (Mezzadri, "How to generate random matrices
 * from the classical compact groups", Notices AMS 54(5), 2007): Q of the QR decomposition of a
 * standard Gaussian matrix, with each column multiplied by the sign of the matching diagonal entry
 * of R, which makes the distribution exactly Haar. Computed in double precision, stored as float.
 * As a row-major matrix the buffer holds the transpose of Q, which is Haar as well.
 */
inline void make_haar_rotation(raft::resources const& res,
                               uint64_t seed,
                               raft::device_matrix_view<float, int64_t, raft::row_major> out)
{
  const int64_t n = out.extent(0);
  RAFT_EXPECTS(out.extent(1) == n, "make_haar_rotation: the matrix must be square");
  auto stream    = raft::resource::get_cuda_stream(res);
  auto workspace = raft::resource::get_workspace_resource_ref(res);
  rmm::device_uvector<double> g(n * n, stream, workspace);
  rmm::device_uvector<double> q(n * n, stream, workspace);
  rmm::device_uvector<double> r(n * n, stream, workspace);
  raft::random::RngState rng(seed);
  raft::random::normal(res, rng, g.data(), n * n, 0.0, 1.0);
  // column-major n x n views of g, q, r (raw-pointer overload: it takes a plain cudaStream_t)
  raft::linalg::qrGetQR(res,
                        g.data(),
                        q.data(),
                        r.data(),
                        static_cast<int>(n),
                        static_cast<int>(n),
                        static_cast<cudaStream_t>(stream.get()));
  haar_sign_fix_kernel<<<grid_for(n * n, 256), 256, 0, stream.get()>>>(
    q.data(), r.data(), n, out.data_handle());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

/**
 * Rotate rows [m, padded_dim] (already zero-padded) with the index's rotation, batch-invariantly:
 * the Haar matrix through the fixed-order kernel, fht_kac row by row (each row independently).
 * `in` and `out` must not overlap.
 */
template <typename T, typename IdxT>
void rotate_rows(raft::resources const& res,
                 const bitplane_index<T, IdxT>& index,
                 const float* in,
                 float* out,
                 int64_t m)
{
  const int64_t pd = index.padded_dim();
  if (m == 0) { return; }
  if (index.rotation() == rotation_kind::haar) {
    fixed_order_xwt_rows<true>(
      res, in, pd, index.rotation_matrix().data_handle(), pd, out, pd, m, pd, pd);
  } else {
    preprocessing::quantize::rabitq::rotate(
      res,
      index.fht_rotator(),
      raft::make_device_matrix_view<const float, int64_t>(in, m, pd),
      raft::make_device_matrix_view<float, int64_t>(out, m, pd));
  }
}

RAFT_KERNEL set_diagonal_kernel(float* __restrict__ m, int64_t n)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    m[i * n + i] = 1.0f;
  }
}

/** sum over the [n, n] matrix of (sum_k m[i][k] m[j][k] - [i == j])^2, in double precision. */
RAFT_KERNEL orthogonality_defect_kernel(const float* __restrict__ m,
                                        int64_t n,
                                        double* __restrict__ out)
{
  const int64_t total = n * n;
  double acc          = 0;
  for (int64_t e = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; e < total;
       e += int64_t{gridDim.x} * blockDim.x) {
    const int64_t i = e / n;
    const int64_t j = e % n;
    double s        = 0;
    for (int64_t k = 0; k < n; k++) {
      s += static_cast<double>(m[i * n + k]) * m[j * n + k];
    }
    const double d = s - (i == j ? 1.0 : 0.0);
    acc += d * d;
  }
  atomicAdd(out, acc);
}

/**
 * Bound on the relative floating-point error of the rotation as applied to a vector: the
 * orthogonality defect |M M^T - I|_F of the transform as stored (M = rotate(I)), plus the rounding
 * of applying it to an arbitrary vector: for the dense matrix, a compensated dot product per output
 * (u |y| + gamma_D^2 |M| |x|, with |abs(M)|_2 <= |M|_F = sqrt(D)); for fht_kac, the butterfly
 * depth of the four Hadamard passes. Plus the rounding of the normalization for the cosine metric.
 */
template <typename T, typename IdxT>
auto measure_rotation_error(raft::resources const& res, const bitplane_index<T, IdxT>& index)
  -> float
{
  auto stream     = raft::resource::get_cuda_stream(res);
  auto workspace  = raft::resource::get_workspace_resource_ref(res);
  const int64_t n = index.padded_dim();
  rmm::device_uvector<float> eye(n * n, stream, workspace);
  rmm::device_uvector<float> m(n * n, stream, workspace);
  RAFT_CUDA_TRY(cudaMemsetAsync(eye.data(), 0, sizeof(float) * n * n, stream.get()));
  set_diagonal_kernel<<<grid_for(n, 256), 256, 0, stream.get()>>>(eye.data(), n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  rotate_rows(res, index, eye.data(), m.data(), n);
  rmm::device_uvector<double> acc(1, stream, workspace);
  RAFT_CUDA_TRY(cudaMemsetAsync(acc.data(), 0, sizeof(double), stream.get()));
  orthogonality_defect_kernel<<<grid_for(n * n, 256, 64), 256, 0, stream.get()>>>(
    m.data(), n, acc.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  double defect2 = 0;
  raft::copy(&defect2, acc.data(), 1, stream);
  raft::resource::sync_stream(res);
  double rounding = 0;
  if (index.rotation() == rotation_kind::haar) {
    const double g = fp32_gamma(n);
    rounding       = 0x1p-24 + g * g * std::sqrt(static_cast<double>(n));
  } else {
    const auto log_n = static_cast<int64_t>(std::ceil(std::log2(static_cast<double>(n))));
    rounding         = 2.0 * fp32_gamma(4 * log_n + 8);
  }
  // e has a floor of 2^-22 (4 u, with u = 2^-24): the bound is at least 2^-22 even when the
  // measured defect is 0
  const bool cosine      = index.metric() == cuvs::distance::DistanceType::CosineExpanded;
  const double normalize = cosine ? 4.0 * 0x1p-24 : 0.0;
  const double e         = std::sqrt(defect2) + 2.0 * rounding + normalize + 0x1p-22;
  // the binary64 sum and sqrt round, and the cast to float rounds to nearest: 1 + 1e-3 keeps the
  // returned bound above e
  return static_cast<float>(e * (1.0 + 1e-3));
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
