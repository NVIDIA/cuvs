/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

// Lean CUDA-intrinsic boundary for JIT-LTO fatbin fragments. Included by all batched fatbin TUs;
// avoids transitively pulling <cuda/stream>, <cuda/std/span>, and <cooperative_groups.h> via
// raft/util/{cudart_utils.hpp,device_loads_stores.cuh,device_atomics.cuh} into every fatbin TU.
namespace cuvs::neighbors::detail::jit_device {

inline constexpr int kWarpSize = 32;

template <typename IntT>
__host__ __device__ __forceinline__ constexpr bool is_power_of_two(IntT n) noexcept
{
  return n > 0 && (n & (n - 1)) == 0;
}

template <typename IntT>
__host__ __device__ __forceinline__ constexpr IntT div_rounding_up_unsafe(IntT a, IntT b) noexcept
{
  return (a + b - 1) / b;
}

template <typename IntT>
__host__ __device__ __forceinline__ constexpr IntT div_rounding_up_safe(IntT a, IntT b) noexcept
{
  return (a > 0) ? (1 + (a - 1) / b) : 0;
}

template <typename IntT>
__host__ __device__ __forceinline__ constexpr IntT round_up_safe(IntT a, IntT b) noexcept
{
  return div_rounding_up_safe(a, b) * b;
}

template <typename IntT>
__host__ __device__ __forceinline__ constexpr IntT ceildiv(IntT a, IntT b) noexcept
{
  return (a + b - 1) / b;
}

namespace detail {

template <typename T>
__host__ __device__ __forceinline__ constexpr T log2_pow2(T v) noexcept
{
  T r = 0;
  while (v > 1) {
    v >>= 1;
    ++r;
  }
  return r;
}

struct half_constexpr : __half {
  constexpr explicit inline half_constexpr(uint16_t u) : __half() { __x = u; }
};

}  // namespace detail

template <auto Val>
struct Pow2 {
  using Type = decltype(Val);
  static_assert(std::is_integral_v<Type> && is_power_of_two(Val));

  static constexpr Type Value = Val;
  static constexpr Type Log2  = detail::log2_pow2(Val);
  static constexpr Type Mask  = Val - 1;

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr T div(T x) noexcept
  {
    return x >> Log2;
  }

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr T mod(T x) noexcept
  {
    return x & static_cast<T>(Mask);
  }

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr T roundDown(T x) noexcept
  {
    return x & ~static_cast<T>(Mask);
  }

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr T* roundDown(T* p) noexcept
  {
    return reinterpret_cast<T*>(roundDown(reinterpret_cast<uintptr_t>(p)));
  }

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr T roundUp(T x) noexcept
  {
    return roundDown(static_cast<T>(x + static_cast<T>(Mask)));
  }

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr T* roundUp(T* p) noexcept
  {
    return reinterpret_cast<T*>(roundUp(reinterpret_cast<uintptr_t>(p)));
  }

  template <typename T>
  __host__ __device__ __forceinline__ static constexpr const T* roundUp(const T* p) noexcept
  {
    return reinterpret_cast<const T*>(roundUp(reinterpret_cast<uintptr_t>(p)));
  }

  template <typename T, typename U>
  __host__ __device__ __forceinline__ static constexpr bool areSameAlignOffsets(const T* a,
                                                                                const U* b) noexcept
  {
    return mod(reinterpret_cast<uintptr_t>(a)) == mod(reinterpret_cast<uintptr_t>(b));
  }
};

struct identity_op {
  template <typename T>
  __host__ __device__ __forceinline__ constexpr T operator()(T x) const noexcept
  {
    return x;
  }
};

template <typename T>
constexpr T lower_bound()
{
  if constexpr (std::numeric_limits<T>::has_infinity && std::numeric_limits<T>::is_signed) {
    return -std::numeric_limits<T>::infinity();
  }
  return std::numeric_limits<T>::lowest();
}

template <typename T>
constexpr T upper_bound()
{
  if constexpr (std::numeric_limits<T>::has_infinity) { return std::numeric_limits<T>::infinity(); }
  return std::numeric_limits<T>::max();
}

template <>
constexpr inline half lower_bound<half>()
{
  return static_cast<half>(detail::half_constexpr{0xfc00u});
}

template <>
constexpr inline half upper_bound<half>()
{
  return static_cast<half>(detail::half_constexpr{0x7c00u});
}

#ifdef __CUDACC__

__device__ __forceinline__ int lane_id()
{
  int id;
  asm("mov.u32 %0, %laneid;" : "=r"(id));
  return id;
}

template <typename T>
__device__ __forceinline__ T
shfl(T val, int src_lane, int width = kWarpSize, uint32_t mask = 0xffffffffu)
{
  if constexpr (sizeof(T) == 1) {
    return static_cast<T>(__shfl_sync(mask, static_cast<int>(val), src_lane, width));
  } else {
    return __shfl_sync(mask, val, src_lane, width);
  }
}

template <typename T>
__device__ __forceinline__ T
shfl_xor(T val, int lane_mask, int width = kWarpSize, uint32_t mask = 0xffffffffu)
{
  if constexpr (sizeof(T) == 1) {
    return static_cast<T>(__shfl_xor_sync(mask, static_cast<int>(val), lane_mask, width));
  } else {
    return __shfl_xor_sync(mask, val, lane_mask, width);
  }
}

__device__ __forceinline__ uint32_t ballot(bool pred, uint32_t mask = 0xffffffffu)
{
  return __ballot_sync(mask, pred);
}

__device__ __forceinline__ bool any(bool pred, uint32_t mask = 0xffffffffu)
{
  return __any_sync(mask, pred) != 0;
}

__device__ __forceinline__ int32_t dp4a(int32_t a, int32_t b, int32_t c)
{
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  auto ca = *reinterpret_cast<char4*>(&a);
  auto cb = *reinterpret_cast<char4*>(&b);
  return c + int32_t(ca.x) * int32_t(cb.x) + int32_t(ca.y) * int32_t(cb.y) +
         int32_t(ca.z) * int32_t(cb.z) + int32_t(ca.w) * int32_t(cb.w);
#endif
}

__device__ __forceinline__ uint32_t dp4a(uint32_t a, uint32_t b, uint32_t c)
{
#if __CUDA_ARCH__ >= 610
  return __dp4a(a, b, c);
#else
  auto ca = *reinterpret_cast<uchar4*>(&a);
  auto cb = *reinterpret_cast<uchar4*>(&b);
  return c + uint32_t(ca.x) * uint32_t(cb.x) + uint32_t(ca.y) * uint32_t(cb.y) +
         uint32_t(ca.z) * uint32_t(cb.z) + uint32_t(ca.w) * uint32_t(cb.w);
#endif
}

__device__ __forceinline__ float atomic_min_float(float* addr, float val)
{
  if (isnan(val)) { return *addr; }
  return (val >= 0.0f)
           ? __int_as_float(atomicMin(reinterpret_cast<int*>(addr), __float_as_int(val)))
           : __uint_as_float(
               atomicMax(reinterpret_cast<unsigned int*>(addr), __float_as_uint(val)));
}

template <typename T, int N>
struct io_type;
template <typename T>
struct io_type<T, 1> {
  using type = T;
};
template <>
struct io_type<uint8_t, 2> {
  using type = uint16_t;
};
template <>
struct io_type<uint8_t, 4> {
  using type = uint32_t;
};
template <>
struct io_type<uint8_t, 8> {
  using type = uint2;
};
template <>
struct io_type<uint8_t, 16> {
  using type = uint4;
};
template <>
struct io_type<int8_t, 2> {
  using type = int16_t;
};
template <>
struct io_type<int8_t, 4> {
  using type = int32_t;
};
template <>
struct io_type<int8_t, 8> {
  using type = int2;
};
template <>
struct io_type<int8_t, 16> {
  using type = int4;
};
template <>
struct io_type<__half, 2> {
  using type = __half2;
};
template <>
struct io_type<__half, 4> {
  using type = uint2;
};
template <>
struct io_type<__half, 8> {
  using type = uint4;
};
template <>
struct io_type<uint32_t, 2> {
  using type = uint2;
};
template <>
struct io_type<uint32_t, 4> {
  using type = uint4;
};
template <>
struct io_type<int32_t, 2> {
  using type = int2;
};
template <>
struct io_type<int32_t, 4> {
  using type = int4;
};
template <>
struct io_type<float, 2> {
  using type = float2;
};
template <>
struct io_type<float, 4> {
  using type = float4;
};
template <>
struct io_type<double, 2> {
  using type = double2;
};

template <typename MathT, int VecLen>
struct vec_txn {
  using math_t = MathT;
  using io_t   = typename io_type<MathT, VecLen>::type;

  static constexpr int Ratio = VecLen;

  struct alignas(io_t) val_t {
    math_t data[VecLen];
  } val;

  __device__ __forceinline__ io_t* vectorized_data() { return reinterpret_cast<io_t*>(val.data); }
  __device__ __forceinline__ const io_t* vectorized_data() const
  {
    return reinterpret_cast<const io_t*>(val.data);
  }
  __device__ __forceinline__ void load(const math_t* ptr, size_t idx)
  {
    *vectorized_data() = reinterpret_cast<const io_t*>(ptr + idx)[0];
  }
};

template <typename T, int N>
__device__ __forceinline__ void ldg(T (&out)[N], const T* addr)
{
  constexpr size_t kBytes = sizeof(T) * N;
  if constexpr (kBytes == 16) {
    uint4 v                        = __ldg(reinterpret_cast<const uint4*>(addr));
    *reinterpret_cast<uint4*>(out) = v;
  } else if constexpr (kBytes == 8) {
    uint2 v                        = __ldg(reinterpret_cast<const uint2*>(addr));
    *reinterpret_cast<uint2*>(out) = v;
  } else if constexpr (kBytes == 4) {
    uint32_t v                        = __ldg(reinterpret_cast<const uint32_t*>(addr));
    *reinterpret_cast<uint32_t*>(out) = v;
  } else if constexpr (kBytes == 2) {
    uint16_t v                        = __ldg(reinterpret_cast<const uint16_t*>(addr));
    *reinterpret_cast<uint16_t*>(out) = v;
  } else if constexpr (kBytes == 1) {
    out[0] = __ldg(addr);
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out[i] = __ldg(addr + i);
    }
  }
}

template <typename T, int N>
__device__ __forceinline__ void lds(T (&out)[N], const T* addr)
{
  constexpr size_t kBytes = sizeof(T) * N;
  auto saddr              = __cvta_generic_to_shared(addr);
  if constexpr (kBytes == 16) {
    uint4 v;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(saddr));
    *reinterpret_cast<uint4*>(out) = v;
  } else if constexpr (kBytes == 8) {
    uint2 v;
    asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(saddr));
    *reinterpret_cast<uint2*>(out) = v;
  } else if constexpr (kBytes == 4) {
    uint32_t v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "l"(saddr));
    *reinterpret_cast<uint32_t*>(out) = v;
  } else if constexpr (kBytes == 2) {
    uint16_t v;
    asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "l"(saddr));
    *reinterpret_cast<uint16_t*>(out) = v;
  } else if constexpr (kBytes == 1) {
    uint32_t v;
    asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "l"(saddr));
    *reinterpret_cast<uint8_t*>(out) = static_cast<uint8_t>(v);
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      out[i] = addr[i];
    }
  }
}

template <typename T, int N>
__device__ __forceinline__ void sts(T* addr, const T (&in)[N])
{
  constexpr size_t kBytes = sizeof(T) * N;
  auto saddr              = __cvta_generic_to_shared(addr);
  if constexpr (kBytes == 16) {
    uint4 v = *reinterpret_cast<const uint4*>(in);
    asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(saddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
  } else if constexpr (kBytes == 8) {
    uint2 v = *reinterpret_cast<const uint2*>(in);
    asm volatile("st.shared.v2.u32 [%0], {%1, %2};" : : "l"(saddr), "r"(v.x), "r"(v.y));
  } else if constexpr (kBytes == 4) {
    uint32_t v = *reinterpret_cast<const uint32_t*>(in);
    asm volatile("st.shared.u32 [%0], %1;" : : "l"(saddr), "r"(v));
  } else if constexpr (kBytes == 2) {
    uint16_t v = *reinterpret_cast<const uint16_t*>(in);
    asm volatile("st.shared.u16 [%0], %1;" : : "l"(saddr), "h"(v));
  } else if constexpr (kBytes == 1) {
    uint32_t v = *reinterpret_cast<const uint8_t*>(in);
    asm volatile("st.shared.u8 [%0], %1;" : : "l"(saddr), "r"(v));
  } else {
#pragma unroll
    for (int i = 0; i < N; ++i) {
      addr[i] = in[i];
    }
  }
}

template <int VecBytes = 16, typename T>
__device__ __forceinline__ void copy_vectorized(T* out, const T* in, uint32_t n)
{
  constexpr int VecElems = VecBytes / sizeof(T);
  using align_bytes      = Pow2<static_cast<size_t>(VecBytes)>;
  if constexpr (VecElems > 1) {
    using align_elems = Pow2<VecElems>;
    if (!align_bytes::areSameAlignOffsets(out, in)) {
      copy_vectorized<(VecBytes >> 1), T>(out, in, n);
      return;
    }
    const uint32_t head = static_cast<uint32_t>(align_bytes::roundUp(in) - in);
    if (head > 0) {
      const uint32_t head_clamped = head < n ? head : n;
      copy_vectorized<sizeof(T), T>(out, in, head_clamped);
      n -= head_clamped;
      in += head_clamped;
      out += head_clamped;
    }
    using vec_t = typename io_type<T, VecElems>::type;
    copy_vectorized<sizeof(vec_t), vec_t>(
      reinterpret_cast<vec_t*>(out), reinterpret_cast<const vec_t*>(in), align_elems::div(n));
    const uint32_t tail = align_elems::mod(n);
    if (tail > 0) {
      n -= tail;
      copy_vectorized<sizeof(T), T>(out + n, in + n, tail);
    }
  } else {
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
      out[i] = in[i];
    }
  }
}

#endif  // __CUDACC__

}  // namespace cuvs::neighbors::detail::jit_device
