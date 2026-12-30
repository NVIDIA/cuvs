/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "snmg_helpers.hpp"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <cuda/stream>
#include <rmm/exec_policy.hpp>

#include <thrust/functional.h>
#include <thrust/transform.h>

#include <cstdint>

namespace cuvs::neighbors::snmg::detail {

namespace {

template <typename T>
struct add_scalar_op {
  T scalar;
  __device__ __forceinline__ T operator()(T v) const { return v + scalar; }
};

}  // namespace

void negate_floats(raft::resources const& handle, float* data, int64_t n)
{
  if (n <= 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream.get()}),
                    data,
                    data + n,
                    data,
                    thrust::negate<float>{});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void add_scalar(raft::resources const& handle, int64_t* data, int64_t scalar, int64_t n)
{
  if (n <= 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream.get()}),
                    data,
                    data + n,
                    data,
                    add_scalar_op<int64_t>{scalar});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void add_scalar(raft::resources const& handle, uint32_t* data, uint32_t scalar, int64_t n)
{
  if (n <= 0) { return; }
  auto stream = raft::resource::get_cuda_stream(handle);
  thrust::transform(rmm::exec_policy_nosync(cuda::stream_ref{stream.get()}),
                    data,
                    data + n,
                    data,
                    add_scalar_op<uint32_t>{scalar});
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

}  // namespace cuvs::neighbors::snmg::detail
