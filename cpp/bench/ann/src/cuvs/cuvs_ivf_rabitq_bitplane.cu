/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cuvs_ivf_rabitq_bitplane_shards.h"
#include "cuvs_ivf_rabitq_bitplane_wrapper.h"

namespace cuvs::bench {
template class cuvs_ivf_rabitq_bitplane<float, int64_t>;
template class cuvs_ivf_rabitq_bitplane<half, int64_t>;
template class cuvs_ivf_rabitq_bitplane_shards<float, int64_t>;
template class cuvs_ivf_rabitq_bitplane_shards<half, int64_t>;
}  // namespace cuvs::bench
