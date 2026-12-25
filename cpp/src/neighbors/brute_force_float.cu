/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "./detail/brute_force_inst.cuh"

namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace brute_force {

CUVS_INST_BFKNN(float, float);

template class cuvs::neighbors::brute_force::index<float, float>;

}  // namespace brute_force
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
