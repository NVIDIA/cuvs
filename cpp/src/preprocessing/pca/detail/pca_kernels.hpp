/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/preprocessing/pca.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <cstdint>

namespace cuvs::preprocessing::pca::detail {

template <typename LayoutT>
void pca_fit_dispatch(raft::resources const& handle,
                      const params& config,
                      raft::device_matrix_view<float, int64_t, LayoutT> input,
                      raft::device_matrix_view<float, int64_t, LayoutT> components,
                      raft::device_vector_view<float, int64_t> explained_var,
                      raft::device_vector_view<float, int64_t> explained_var_ratio,
                      raft::device_vector_view<float, int64_t> singular_vals,
                      raft::device_vector_view<float, int64_t> mu,
                      raft::device_scalar_view<float, int64_t> noise_vars,
                      bool flip_signs_based_on_U);

template <typename LayoutT>
void pca_fit_transform_dispatch(raft::resources const& handle,
                                const params& config,
                                raft::device_matrix_view<float, int64_t, LayoutT> input,
                                raft::device_matrix_view<float, int64_t, LayoutT> trans_input,
                                raft::device_matrix_view<float, int64_t, LayoutT> components,
                                raft::device_vector_view<float, int64_t> explained_var,
                                raft::device_vector_view<float, int64_t> explained_var_ratio,
                                raft::device_vector_view<float, int64_t> singular_vals,
                                raft::device_vector_view<float, int64_t> mu,
                                raft::device_scalar_view<float, int64_t> noise_vars,
                                bool flip_signs_based_on_U);

template <typename LayoutT>
void pca_transform_dispatch(raft::resources const& handle,
                            const params& config,
                            raft::device_matrix_view<float, int64_t, LayoutT> input,
                            raft::device_matrix_view<float, int64_t, LayoutT> components,
                            raft::device_vector_view<float, int64_t> singular_vals,
                            raft::device_vector_view<float, int64_t> mu,
                            raft::device_matrix_view<float, int64_t, LayoutT> trans_input);

template <typename LayoutT>
void pca_inverse_transform_dispatch(raft::resources const& handle,
                                    const params& config,
                                    raft::device_matrix_view<float, int64_t, LayoutT> trans_input,
                                    raft::device_matrix_view<float, int64_t, LayoutT> components,
                                    raft::device_vector_view<float, int64_t> singular_vals,
                                    raft::device_vector_view<float, int64_t> mu,
                                    raft::device_matrix_view<float, int64_t, LayoutT> output);

}  // namespace cuvs::preprocessing::pca::detail
