/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/detail/macros.hpp>

#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace cuvs::spatial::knn::detail::utils {

template <typename T>
struct config {};

template <>
struct config<double> {
  using value_t                    = double;
  static constexpr double kDivisor = 1.0;
};
template <>
struct config<float> {
  using value_t                    = float;
  static constexpr double kDivisor = 1.0;
};
template <>
struct config<half> {
  using value_t                    = half;
  static constexpr double kDivisor = 1.0;
};
template <>
struct config<uint8_t> {
  using value_t                    = uint32_t;
  static constexpr double kDivisor = 256.0;
};
template <>
struct config<int8_t> {
  using value_t                    = int32_t;
  static constexpr double kDivisor = 128.0;
};

#ifdef __CUDACC__
/**
 * @brief Converting values between the types taking into account scaling factors
 * for the integral types.
 *
 * @tparam T target type of the mapping.
 */
template <typename T>
struct mapping {
  /**
   * @defgroup
   * @brief Cast and possibly scale a value of the source type `S` to the target type `T`.
   *
   * @tparam S source type
   * @param x source value
   * @{
   */
  template <typename S>
  RAFT_INLINE_FUNCTION constexpr auto operator()(const S& x) const
    -> std::enable_if_t<std::is_same_v<S, T>, T>
  {
    return x;
  };

  template <typename S>
  RAFT_INLINE_FUNCTION constexpr auto operator()(const S& x) const
    -> std::enable_if_t<!std::is_same_v<S, T>, T>
  {
    constexpr double kMult = config<T>::kDivisor / config<S>::kDivisor;
    if constexpr (std::is_floating_point_v<S>) { return static_cast<T>(x * static_cast<S>(kMult)); }
    if constexpr (std::is_floating_point_v<T>) { return static_cast<T>(x) * static_cast<T>(kMult); }
    return static_cast<T>(static_cast<float>(x) * static_cast<float>(kMult));
  };

  /** Allow RAFT kernels to pass unused metadata, such as an element index. */
  template <typename S, typename... UnusedArgs>
  RAFT_INLINE_FUNCTION constexpr auto operator()(const S& x, UnusedArgs...) const
    -> std::enable_if_t<(sizeof...(UnusedArgs) > 0), T>
  {
    return (*this)(x);
  };
  /** @} */
};

template <>
template <>
RAFT_INLINE_FUNCTION constexpr auto mapping<int8_t>::operator()(const uint8_t& x) const -> int8_t
{
  // Avoid overflows when converting uint8_t -> int_8
  return static_cast<int8_t>(x >> 1);
}

template <>
template <>
RAFT_INLINE_FUNCTION constexpr auto mapping<int8_t>::operator()(const float& x) const -> int8_t
{
  // Carefully clamp floats if out-of-bounds.
  const float v = x * 128.0f;
  return static_cast<int8_t>(v < -128.0f ? -128.0f : (v > 127.0f ? 127.0f : v));
}
#else
template <typename T>
struct mapping {};
#endif

}  // namespace cuvs::spatial::knn::detail::utils
