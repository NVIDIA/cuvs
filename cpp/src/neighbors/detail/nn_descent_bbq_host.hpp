/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include "../../preprocessing/quantize/detail/bbq_distance.cuh"
#include "nn_descent_bbq_types.hpp"

namespace cuvs::neighbors::detail::bbq {

using host_layout = cuvs::preprocessing::quantize::bbq::bbq_code_layout;
inline bbq_code_layout to_layout(host_layout layout)
{
  switch (layout) {
    case host_layout::packed_1b: return bbq_code_layout::packed_1b;
    case host_layout::transposed_2b: return bbq_code_layout::transposed_2b;
    case host_layout::transposed_4b: return bbq_code_layout::transposed_4b;
    case host_layout::packed_4b: return bbq_code_layout::packed_4b;
    case host_layout::packed_7b: return bbq_code_layout::packed_7b;
    case host_layout::packed_8b: return bbq_code_layout::packed_8b;
  }
  RAFT_FAIL("Unknown BBQ code layout %d", static_cast<int>(layout));
}

inline encoding to_encoding(
  cuvs::preprocessing::quantize::bbq::detail::bbq_encoding_view_t const& view)
{
  return {view.codes.data_handle(),
          static_cast<uint32_t>(view.codes.extent(1)),
          view.lower_intervals.data_handle(),
          view.dequant_delta.data_handle(),
          view.dequant_sum_delta.data_handle(),
          view.additional_corrections.data_handle(),
          view.row_norm.data_handle()};
}

}  // namespace cuvs::neighbors::detail::bbq
