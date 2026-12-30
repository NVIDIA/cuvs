/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "nn_descent_bbq.cuh"

namespace cuvs::neighbors::nn_descent::detail {

cudaError_t launch_bbq_join(cudaStream_t stream,
                            size_t nrow,
                            const int* graph_new,
                            const int* rev_graph_new,
                            const int2* sizes_new,
                            const int* graph_old,
                            const int* rev_graph_old,
                            const int2* sizes_old,
                            bbq_raw::encoding dataset_document,
                            bbq_raw::encoding dataset_query,
                            bbq_raw::bbq_code_layout d_layout,
                            bbq_raw::bbq_code_layout q_layout,
                            uint32_t quantizer_dim,
                            const float* centroid_norm_sq,
                            InternalID_t<int>* graph,
                            DistData_t* dists,
                            int* locks,
                            cuvs::distance::DistanceType metric)
{
  const bool self_join = d_layout == q_layout;

  auto launch = [&](auto document_layout, auto query_layout, uint8_t packed_byte_mask = 0xffu) {
    constexpr auto D  = decltype(document_layout)::value;
    constexpr auto Q  = decltype(query_layout)::value;
    using kernel_id_t = InternalID_t<int>;
    if constexpr (Q == bbq_raw::bbq_code_layout::packed_4b) {
      local_join_kernel_bbq_wmma<D, Q, int, kernel_id_t, bbq_raw::identity>
        <<<nrow, BLOCK_SIZE, 0, stream>>>(graph_new,
                                          rev_graph_new,
                                          sizes_new,
                                          graph_old,
                                          rev_graph_old,
                                          sizes_old,
                                          NUM_SAMPLES,
                                          dataset_document,
                                          dataset_query,
                                          quantizer_dim,
                                          centroid_norm_sq,
                                          graph,
                                          dists,
                                          locks,
                                          metric,
                                          bbq_raw::identity{});
    } else {
      local_join_kernel_bbq_simt<D, Q, int, kernel_id_t, bbq_raw::identity>
        <<<nrow, BLOCK_SIZE, 0, stream>>>(graph_new,
                                          rev_graph_new,
                                          sizes_new,
                                          graph_old,
                                          rev_graph_old,
                                          sizes_old,
                                          NUM_SAMPLES,
                                          dataset_document,
                                          dataset_query,
                                          quantizer_dim,
                                          centroid_norm_sq,
                                          graph,
                                          dists,
                                          locks,
                                          metric,
                                          bbq_raw::identity{},
                                          packed_byte_mask);
    }
  };
  if (self_join) {
    switch (d_layout) {
      case bbq_raw::bbq_code_layout::packed_1b:
        launch(
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_1b>{},
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_1b>{});
        break;
      case bbq_raw::bbq_code_layout::transposed_2b:
        launch(std::integral_constant<bbq_raw::bbq_code_layout,
                                      bbq_raw::bbq_code_layout::transposed_2b>{},
               std::integral_constant<bbq_raw::bbq_code_layout,
                                      bbq_raw::bbq_code_layout::transposed_2b>{});
        break;
      case bbq_raw::bbq_code_layout::packed_4b:
        launch(
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_4b>{},
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_4b>{});
        break;
      case bbq_raw::bbq_code_layout::packed_7b:
        launch(
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_8b>{},
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_8b>{},
          uint8_t{0x7fu});
        break;
      case bbq_raw::bbq_code_layout::packed_8b:
        launch(
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_8b>{},
          std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_8b>{},
          uint8_t{0xffu});
        break;
      default: return cudaErrorInvalidValue;
    }
  } else if (d_layout == bbq_raw::bbq_code_layout::packed_1b &&
             q_layout == bbq_raw::bbq_code_layout::packed_4b) {
    launch(std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_1b>{},
           std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_4b>{});
  } else if (d_layout == bbq_raw::bbq_code_layout::packed_1b &&
             q_layout == bbq_raw::bbq_code_layout::transposed_2b) {
    launch(
      std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_1b>{},
      std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::transposed_2b>{});
  } else if (d_layout == bbq_raw::bbq_code_layout::packed_1b &&
             q_layout == bbq_raw::bbq_code_layout::transposed_4b) {
    launch(
      std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::packed_1b>{},
      std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::transposed_4b>{});
  } else if (d_layout == bbq_raw::bbq_code_layout::transposed_2b &&
             q_layout == bbq_raw::bbq_code_layout::transposed_4b) {
    launch(
      std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::transposed_2b>{},
      std::integral_constant<bbq_raw::bbq_code_layout, bbq_raw::bbq_code_layout::transposed_4b>{});
  } else {
    return cudaErrorInvalidValue;
  }
  return cudaPeekAtLastError();
}

cudaError_t bbq_wmma_arch(cudaFuncAttributes* attr)
{
  auto kernel = local_join_kernel_bbq_wmma<bbq_code_layout::packed_4b,
                                           bbq_code_layout::packed_4b,
                                           int,
                                           InternalID_t<int>,
                                           bbq_raw::identity>;
  return cudaFuncGetAttributes(attr, kernel);
}

}  // namespace cuvs::neighbors::nn_descent::detail
