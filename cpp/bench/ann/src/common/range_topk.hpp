/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * Host helpers of the range mode's top-k path (see `topk_cut_args` in ann_types.hpp): the reset of
 * the candidate slots before an untimed search, and the sign that turns an algorithm's top-k
 * distances into the scores of the cut. Tested by cpp/bench/ann/tests/range_topk_test.cu.
 */

#include "cuda_stub.hpp"  // cudaStream_t

#include <nlohmann/json.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace cuvs::bench {

/**
 * The slot order of one top-k search: +1 if the distances of the first query with two written slots
 * of different distances are ordered best first in the direction of the metric, -1 if they are
 * reversed, +1 if no query shows an order. A slot counts as written if it holds a dataset id and a
 * finite distance (`detail::invalidate_candidates` marks the others). This is a check of the sign
 * only: a slot the search did not write, or wrote from its own scratch, can make it wrong.
 */
inline auto detect_distance_sign(const std::vector<int64_t>& ids,
                                 const std::vector<float>& distances,
                                 int64_t n_queries,
                                 int64_t k,
                                 int64_t n_rows,
                                 bool larger_is_better) -> float
{
  for (int64_t q = 0; q < n_queries; q++) {
    int64_t first = -1, last = -1;
    for (int64_t j = 0; j < k; j++) {
      auto id = ids[q * k + j];
      if (id < 0 || id >= n_rows || !std::isfinite(distances[q * k + j])) { continue; }
      if (first < 0) { first = j; }
      last = j;
    }
    if (first < 0 || last == first) { continue; }
    auto d0 = distances[q * k + first];
    auto d1 = distances[q * k + last];
    if (d0 == d1) { continue; }
    return (larger_is_better ? d0 > d1 : d0 < d1) ? 1.0f : -1.0f;
  }
  return 1.0f;
}

/**
 * The factor that turns an algorithm's top-k distances into the scores of the cut (see
 * `topk_cut_args::distance_sign`). It comes from the metric and the search parameters, never from
 * the candidates: brute force, IVF-Flat, IVF-PQ and CAGRA return their distances in the metric's
 * own order (inner product: the similarity, larger is nearer; L2: the distance, smaller is nearer),
 * so it is +1. The search parameter `distance_sign`, the number 1 or -1, sets it for an algorithm
 * with another convention. IVF-RaBitQ searches by L2 whatever the dataset's metric, so no sign
 * turns its distances into inner products: on an inner product dataset it needs `refine`, which
 * re-scores the candidates.
 *
 * @throws std::invalid_argument for any other `distance_sign`, or IVF-RaBitQ without `refine` on an
 * inner product dataset.
 */
inline auto configured_distance_sign(const nlohmann::json& search_param,
                                     const std::string& algo,
                                     bool larger_is_better) -> float
{
  float sign = 1.0f;
  if (search_param.contains("distance_sign")) {
    const auto& v = search_param.at("distance_sign");
    if (!v.is_number() || (v.get<double>() != 1.0 && v.get<double>() != -1.0)) {
      throw std::invalid_argument("distance_sign must be the number 1 or -1");
    }
    sign = v.get<float>();
  }
  if (larger_is_better && algo == "cuvs_ivf_rabitq" && !search_param.value("refine", false)) {
    throw std::invalid_argument(
      "cuvs_ivf_rabitq returns L2 estimates whatever the dataset's metric: an inner_product range "
      "search through its top-k needs refine: true");
  }
  return sign;
}

/** The sign of the cut and the slot-order check of one untimed search. */
struct distance_sign_choice {
  /** The factor of the cut: `configured_distance_sign`. */
  float applied = 1.0f;
  /** `detect_distance_sign` of the search's candidates; never applied. */
  float detected = 1.0f;
};

/**
 * The sign of the cut for the candidates of one untimed top-k search (`ids`, `distances`:
 * [n_queries, k] on the host): the configured sign, checked against the slot order.
 *
 * @throws std::invalid_argument as `configured_distance_sign`.
 */
inline auto choose_distance_sign(const nlohmann::json& search_param,
                                 const std::string& algo,
                                 bool larger_is_better,
                                 const std::vector<int64_t>& ids,
                                 const std::vector<float>& distances,
                                 int64_t n_queries,
                                 int64_t k,
                                 int64_t n_rows) -> distance_sign_choice
{
  distance_sign_choice c;
  c.applied  = configured_distance_sign(search_param, algo, larger_is_better);
  c.detected = detect_distance_sign(ids, distances, n_queries, k, n_rows, larger_is_better);
  return c;
}

namespace detail {

/**
 * Marks `n` top-k candidate slots unwritten (id -1, a NaN distance) before an untimed search, and
 * waits for it. A slot the algorithm does not write then cannot hand the cut an earlier call's or
 * an earlier configuration's candidate: the cut skips ids outside [0, n_rows), and a NaN score is
 * in no radius. The bytes are 0xff, not 0: id 0 is a dataset row, and distance 0 is within an L2
 * radius.
 *
 * @throws std::runtime_error if a CUDA call fails (the candidates may then be stale).
 */
inline void invalidate_candidates(int64_t* ids,
                                  float* distances,
                                  size_t n,
                                  [[maybe_unused]] cudaStream_t stream)
{
  if (n == 0) { return; }
#ifndef BUILD_CPU_ONLY
  auto check = [](cudaError_t e) {
    if (e != cudaSuccess) {
      throw std::runtime_error(std::string("invalidating the top-k candidates: ") +
                               cudaGetErrorName(e) + " (" + cudaGetErrorString(e) + ")");
    }
  };
  check(cudaMemsetAsync(ids, 0xff, n * sizeof(int64_t), stream));
  check(cudaMemsetAsync(distances, 0xff, n * sizeof(float), stream));
  check(cudaStreamSynchronize(stream));
#else
  std::memset(ids, 0xff, n * sizeof(int64_t));
  std::memset(distances, 0xff, n * sizeof(float));
#endif
}

}  // namespace detail
}  // namespace cuvs::bench
