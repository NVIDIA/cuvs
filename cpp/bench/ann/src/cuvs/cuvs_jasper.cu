/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cuvs_jasper_wrapper.h"

namespace cuvs::bench {
template class cuvs_jasper<float>;
template class cuvs_jasper<half>;
}  // namespace cuvs::bench
