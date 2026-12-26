/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <utility>

namespace cuvs::distance::detail {

enum class pairwise_cutlass_mode : uint8_t { l2, l2_sqrt, cosine };

template <typename IdxT, typename DataT, typename OutT, typename FinOpT>
struct pairwise_matrix_params {
  IdxT m;
  IdxT n;
  IdxT k;
  IdxT ldx;
  IdxT ldy;
  IdxT ld_out;
  const DataT* x;
  const DataT* y;
  const OutT* x_norm;
  const OutT* y_norm;
  OutT* out;
  FinOpT fin_op;
  bool is_row_major;

  /// @brief: Flips the x and y input and corresponding sizes
  void flip_x_and_y()
  {
    // Flip m, n; ldx, ldy; x, y; x_norm, y_norm.
    std::swap(m, n);
    std::swap(ldx, ldy);
    std::swap(x, y);
    std::swap(x_norm, y_norm);
  }
};

}  // namespace cuvs::distance::detail
