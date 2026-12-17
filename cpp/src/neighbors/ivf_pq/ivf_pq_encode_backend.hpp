/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/neighbors/ivf_pq.hpp>

#include <raft/core/error.hpp>

#include <cstdint>

namespace cuvs::neighbors::ivf_pq::detail {

/**
 * Throws if an index with this codebook, `pq_bits` and `pq_len` cannot use the PQ-encode
 * backend. The compute capability of the GPU is not checked here: an index can be built or loaded
 * on a different device than the one that runs `transform`.
 */
inline void check_encode_backend_supported(pq_encode_backend backend,
                                           codebook_gen codebook_kind,
                                           uint32_t pq_bits,
                                           uint32_t pq_len)
{
  if (backend == pq_encode_backend::BASELINE) { return; }
  RAFT_EXPECTS(codebook_kind == codebook_gen::PER_SUBSPACE && pq_bits == 8,
               "index_params::encode_backend other than BASELINE needs a PER_SUBSPACE codebook "
               "with pq_bits == 8");
  if (backend == pq_encode_backend::SIMT) {
    RAFT_EXPECTS(pq_len >= 1 && pq_len <= 32,
                 "pq_encode_backend::SIMT needs 1 <= pq_len <= 32 (got %u)",
                 pq_len);
  } else {
    RAFT_EXPECTS(pq_len >= 8 && pq_len <= 32 && pq_len % 8 == 0,
                 "pq_encode_backend::TENSOR and TENSOR3 need pq_len in {8, 16, 24, 32} (got %u)",
                 pq_len);
  }
}

/** Access to the private PQ-encode backend of an `ivf_pq::index`. */
struct encode_backend_access {
  /** Sets the backend of an index, which must be able to use it. */
  template <typename IdxT>
  static void set(index<IdxT>& idx, pq_encode_backend backend)
  {
    check_encode_backend_supported(backend, idx.codebook_kind(), idx.pq_bits(), idx.pq_len());
    idx.encode_backend_ = backend;
  }
};

}  // namespace cuvs::neighbors::ivf_pq::detail
