/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace cuvs::neighbors::epsilon_neighborhood::detail {

template <typename DataT>
cudaError_t launch_eps_unexp_l2_sq_neighborhood(bool* adj,
                                                void* vd,
                                                bool vd_is_64bit,
                                                const DataT* x,
                                                const DataT* y,
                                                int64_t m,
                                                int64_t n,
                                                int64_t k,
                                                DataT eps,
                                                cudaStream_t stream);

}  // namespace cuvs::neighbors::epsilon_neighborhood::detail
