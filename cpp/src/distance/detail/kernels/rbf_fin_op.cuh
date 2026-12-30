/*
 * SPDX-FileCopyrightText: Copyright (c) 2019-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

/*
 * This file defines rbf_fin_op, which is used in GramMatrixBase.
 *
 * This struct has been moved to a separate file, so that it is cheap to include
 * in distance/distance-ext.cuh, where an instance of cuvs::distance::distance
 * with the rbf_fin_op is instantiated.
 *
 */

#include "../distance_ops/device_math.cuh"
#include <raft/core/detail/macros.hpp>  // _RAFT_HOST_DEVICE, RAFT_INLINE_FUNCTION

namespace cuvs::distance::kernels {

/** @brief: Final op for Gram matrix with RBF kernel.
 *
 * Calculates output = e^(-gain * in)
 *
 */
template <typename OutT>
struct rbf_fin_op {
  OutT gain;

  explicit _RAFT_HOST_DEVICE rbf_fin_op(OutT gain_) noexcept : gain(gain_) {}

  template <typename... Args>
  RAFT_INLINE_FUNCTION OutT operator()(OutT d_val, Args... unused_args)
  {
    return cuvs::distance::detail::ops::math::exp(-gain * d_val);
  }
};  // struct rbf_fin_op

}  // namespace cuvs::distance::kernels
