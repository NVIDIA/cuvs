/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::core::detail::shared_ops {

// Common deduplicated Thrust/CUB device primitives compiled once in shared_thrust_ops.cu.
void fill_f32(float* dst, size_t n, float val, cudaStream_t stream);
void fill_f64(double* dst, size_t n, double val, cudaStream_t stream);
void fill_i32(int* dst, size_t n, int val, cudaStream_t stream);
void fill_u32(uint32_t* dst, size_t n, uint32_t val, cudaStream_t stream);
void fill_i64(int64_t* dst, size_t n, int64_t val, cudaStream_t stream);

void fill_kvp_f32_i32(void* dst, size_t n, int key, float val, cudaStream_t stream);
void fill_kvp_f32_i64(void* dst, size_t n, int64_t key, float val, cudaStream_t stream);
void fill_kvp_f64_i32(void* dst, size_t n, int key, double val, cudaStream_t stream);
void fill_kvp_f64_i64(void* dst, size_t n, int64_t key, double val, cudaStream_t stream);

void sequence_i64(int64_t* dst, size_t n, cudaStream_t stream);
void sequence_u32(uint32_t* dst, size_t n, cudaStream_t stream);

void cast_i32_to_i64(int64_t* dst, const int* src, size_t n, cudaStream_t stream);
void cast_f16_to_f32(float* dst, const half* src, size_t n, cudaStream_t stream);
void cast_f32_to_f16(half* dst, const float* src, size_t n, cudaStream_t stream);
void cast_i8_to_f32(float* dst, const int8_t* src, size_t n, float scale, cudaStream_t stream);
void cast_u8_to_f32(float* dst, const uint8_t* src, size_t n, float scale, cudaStream_t stream);

void add_arrays_f32(float* out, const float* a, const float* b, size_t n, cudaStream_t stream);
void add_arrays_f64(double* out, const double* a, const double* b, size_t n, cudaStream_t stream);
void add_arrays_u32(
  uint32_t* out, const uint32_t* a, const uint32_t* b, size_t n, cudaStream_t stream);
void add_arrays_u64(unsigned long long* out,
                    const unsigned long long* a,
                    const unsigned long long* b,
                    size_t n,
                    cudaStream_t stream);

void gather_f32_i64(float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream);
void gather_i64_i64(
  int64_t* out, const int64_t* in, const int64_t* map, size_t n, cudaStream_t stream);
void scatter_f32_i64(
  float* out, const float* in, const int64_t* map, size_t n, cudaStream_t stream);
void scatter_i64_i64(
  int64_t* out, const int64_t* in, const int64_t* map, size_t n, cudaStream_t stream);

void fill_modulo_u32(uint32_t* out, size_t n, size_t mod, cudaStream_t stream);
void fill_modulo_i64(int64_t* out, size_t n, size_t mod, cudaStream_t stream);
void fill_div_i64(int64_t* out, size_t n, size_t denom, cudaStream_t stream);

void postprocess_distances_f32(
  float* out, const float* in, size_t n, bool take_sqrt, float scale, cudaStream_t stream);
void postprocess_distances_f16_to_f32(
  float* out, const half* in, size_t n, bool take_sqrt, float scale, cudaStream_t stream);

void reduce_max_i32(const int* data, size_t n, int* out_max, cudaStream_t stream);
void count_unique_sorted_i64(const int64_t* sorted,
                             size_t n,
                             int64_t* d_transitions,
                             cudaStream_t stream);
cudaError_t any_non_finite_f32(cudaStream_t stream,
                               const float* data,
                               int64_t count,
                               uint32_t* d_found);
void landmark_lower_bound_i64(
  const uint64_t* keys, int64_t m, int64_t landmarks, int64_t* indptr, cudaStream_t stream);

}  // namespace cuvs::core::detail::shared_ops
