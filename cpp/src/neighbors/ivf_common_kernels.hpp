/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>

namespace cuvs::neighbors::ivf::detail {

cudaError_t launch_chunk_indices(dim3 grid_dim,
                                 dim3 block_dim,
                                 uint32_t n_probes,
                                 const uint32_t* cluster_sizes,
                                 const uint32_t* clusters_to_probe,
                                 uint32_t* chunk_indices,
                                 uint32_t* n_samples,
                                 cudaStream_t stream);

cudaError_t sort_cluster_sizes(void* workspace,
                               size_t& bytes,
                               uint32_t* input,
                               uint32_t* output,
                               uint32_t n_lists,
                               cudaStream_t stream);

template <typename IdxT>
void launch_fill_invalid_record(cudaStream_t stream, IdxT* dst, size_t n, IdxT val);

}  // namespace cuvs::neighbors::ivf::detail
