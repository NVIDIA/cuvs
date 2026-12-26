/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "snmg_helpers.hpp"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>

namespace cuvs::neighbors::snmg::detail {

namespace {

RAFT_KERNEL negate_floats_kernel(float* data, int64_t n)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) { data[idx] = -data[idx]; }
}

template <typename T>
RAFT_KERNEL add_scalar_kernel(T* data, T scalar, int64_t n)
{
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) { data[idx] += scalar; }
}

}  // namespace

void negate_floats(raft::resources const& handle, float* data, int64_t n)
{
  if (n <= 0) { return; }
  constexpr int kThreads = 256;
  const int64_t blocks   = raft::div_rounding_up_safe<int64_t>(n, kThreads);
  auto stream            = raft::resource::get_cuda_stream(handle);
  negate_floats_kernel<<<blocks, kThreads, 0, stream.get()>>>(data, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void add_scalar(raft::resources const& handle, int64_t* data, int64_t scalar, int64_t n)
{
  if (n <= 0) { return; }
  constexpr int kThreads = 256;
  const int64_t blocks   = raft::div_rounding_up_safe<int64_t>(n, kThreads);
  auto stream            = raft::resource::get_cuda_stream(handle);
  add_scalar_kernel<<<blocks, kThreads, 0, stream.get()>>>(data, scalar, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void add_scalar(raft::resources const& handle, uint32_t* data, uint32_t scalar, int64_t n)
{
  if (n <= 0) { return; }
  constexpr int kThreads = 256;
  const int64_t blocks   = raft::div_rounding_up_safe<int64_t>(n, kThreads);
  auto stream            = raft::resource::get_cuda_stream(handle);
  add_scalar_kernel<<<blocks, kThreads, 0, stream.get()>>>(data, scalar, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::snmg::detail
