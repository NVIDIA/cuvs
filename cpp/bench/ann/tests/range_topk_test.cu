/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/**
 * Tests of the range mode's top-k path without refine: the reset of the candidate slots and the
 * sign of the scores (common/range_topk.hpp), followed by the cut (cuvs/cuvs_range_topk.cuh).
 *
 * The top-k scratch of a configuration is not cleared when it is allocated, and an algorithm need
 * not write all k slots of a query (IVF-Flat or IVF-PQ when topk exceeds the probed rows). Each
 * case below first fills every slot with stale candidates that look nearer than the ones the search
 * writes, then runs the steps of the untimed sign-check search of `bench_range_search`: reset,
 * search (here: writes the first slots of each query), sign, cut. The cut must return the pairs
 * within the radius with the sign the configuration sets, whatever the slot order suggests.
 *
 * Built as the test BENCH_RANGE_TOPK_TEST when BUILD_TESTS is on (cpp/tests/CMakeLists.txt; for
 * example `./build.sh libcuvs tests --limit-tests=BENCH_RANGE_TOPK_TEST`), and run by ctest. On a
 * GPU it prints one line per check and exits with 0 if every check passed, 1 if one failed, 2 if a
 * CUDA call failed.
 */

#include "../src/common/range_topk.hpp"
#include "../src/cuvs/cuvs_range_topk.cuh"

#include <cuda_runtime_api.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using cuvs::bench::choose_distance_sign;
using cuvs::bench::configured_distance_sign;

int n_checks = 0;
int n_failed = 0;

void check(bool ok, const std::string& name, const std::string& detail = "")
{
  n_checks++;
  if (!ok) { n_failed++; }
  std::printf("[%s] %s%s%s\n",
              ok ? "  OK" : "FAIL",
              name.c_str(),
              ok || detail.empty() ? "" : " -- ",
              ok ? "" : detail.c_str());
}

void cuda_ok(cudaError_t e, const char* what)
{
  if (e == cudaSuccess) { return; }
  std::printf("CUDA error in %s: %s (%s)\n", what, cudaGetErrorName(e), cudaGetErrorString(e));
  std::exit(2);
}

constexpr int64_t kRows = 1000;  // the dataset's rows: the valid ids are [0, kRows)

using slots = std::vector<std::pair<int64_t, float>>;  // (id, distance) per slot

auto ids_text(const std::vector<int64_t>& v) -> std::string
{
  std::string s = "{";
  for (size_t i = 0; i < v.size(); i++) {
    s += (i > 0 ? "," : "") + std::to_string(v[i]);
  }
  return s + "}";
}

struct device_case {
  int64_t n_queries = 0;
  int64_t k         = 0;
  cudaStream_t stream{};
  int64_t* ids        = nullptr;
  float* distances    = nullptr;
  float* radii        = nullptr;
  uint8_t* flags      = nullptr;
  int64_t* counts     = nullptr;
  int64_t* offsets    = nullptr;
  int64_t* out_ids    = nullptr;
  float* out_distance = nullptr;

  device_case(int64_t nq, int64_t kk) : n_queries(nq), k(kk)
  {
    const auto nk = static_cast<size_t>(nq * kk);
    cuda_ok(cudaStreamCreate(&stream), "cudaStreamCreate");
    cuda_ok(cudaMalloc(&ids, nk * sizeof(int64_t)), "cudaMalloc");
    cuda_ok(cudaMalloc(&distances, nk * sizeof(float)), "cudaMalloc");
    cuda_ok(cudaMalloc(&radii, static_cast<size_t>(nq) * sizeof(float)), "cudaMalloc");
    cuda_ok(cudaMalloc(&flags, nk), "cudaMalloc");
    cuda_ok(cudaMalloc(&counts, static_cast<size_t>(nq) * sizeof(int64_t)), "cudaMalloc");
    cuda_ok(cudaMalloc(&offsets, static_cast<size_t>(nq + 1) * sizeof(int64_t)), "cudaMalloc");
    cuda_ok(cudaMalloc(&out_ids, nk * sizeof(int64_t)), "cudaMalloc");
    cuda_ok(cudaMalloc(&out_distance, nk * sizeof(float)), "cudaMalloc");
  }
  device_case(const device_case&)                    = delete;
  auto operator=(const device_case&) -> device_case& = delete;
  ~device_case()
  {
    for (void* p : {static_cast<void*>(ids),
                    static_cast<void*>(distances),
                    static_cast<void*>(radii),
                    static_cast<void*>(flags),
                    static_cast<void*>(counts),
                    static_cast<void*>(offsets),
                    static_cast<void*>(out_ids),
                    static_cast<void*>(out_distance)}) {
      (void)cudaFree(p);
    }
    (void)cudaStreamDestroy(stream);
  }

  /** Every slot of every query: what an earlier call or configuration left there. */
  void fill(const std::vector<slots>& rows)
  {
    std::vector<int64_t> h_ids;
    std::vector<float> h_d;
    for (const auto& row : rows) {
      for (const auto& [id, d] : row) {
        h_ids.push_back(id);
        h_d.push_back(d);
      }
    }
    cuda_ok(cudaMemcpy(ids, h_ids.data(), h_ids.size() * sizeof(int64_t), cudaMemcpyDefault),
            "fill");
    cuda_ok(cudaMemcpy(distances, h_d.data(), h_d.size() * sizeof(float), cudaMemcpyDefault),
            "fill");
  }

  /** The search: writes the first `rows[q].size()` slots of query q, best first, and no other. */
  void search(const std::vector<slots>& rows)
  {
    for (int64_t q = 0; q < n_queries; q++) {
      std::vector<int64_t> h_ids;
      std::vector<float> h_d;
      for (const auto& [id, d] : rows[q]) {
        h_ids.push_back(id);
        h_d.push_back(d);
      }
      if (h_ids.empty()) { continue; }
      cuda_ok(
        cudaMemcpy(ids + q * k, h_ids.data(), h_ids.size() * sizeof(int64_t), cudaMemcpyDefault),
        "search");
      cuda_ok(
        cudaMemcpy(distances + q * k, h_d.data(), h_d.size() * sizeof(float), cudaMemcpyDefault),
        "search");
    }
  }

  void read(std::vector<int64_t>& h_ids, std::vector<float>& h_d) const
  {
    const auto nk = static_cast<size_t>(n_queries * k);
    h_ids.resize(nk);
    h_d.resize(nk);
    cuda_ok(cudaMemcpy(h_ids.data(), ids, nk * sizeof(int64_t), cudaMemcpyDefault), "read");
    cuda_ok(cudaMemcpy(h_d.data(), distances, nk * sizeof(float), cudaMemcpyDefault), "read");
  }

  /** The cut of `bench_range_search`'s top-k path (no refine): the ids within the radius. */
  auto cut(float radius, bool larger_is_better, float sign) -> std::vector<std::vector<int64_t>>
  {
    std::vector<float> h_r(static_cast<size_t>(n_queries), radius);
    cuda_ok(cudaMemcpy(radii, h_r.data(), h_r.size() * sizeof(float), cudaMemcpyDefault), "radii");
    cuvs::bench::topk_cut_args<float> a;
    a.n_queries        = n_queries;
    a.k                = k;
    a.dim              = 1;
    a.neighbors        = ids;
    a.distances        = distances;
    a.radii            = radii;
    a.larger_is_better = larger_is_better;
    a.distance_sign    = sign;
    a.refine           = false;
    a.inner_product    = larger_is_better;
    a.n_rows           = kRows;
    a.scores           = distances;  // in place, as in bench_range_search
    a.flags            = flags;
    a.counts           = counts;
    a.row_offsets      = offsets;
    a.capacity         = n_queries * k;
    a.stream           = stream;
    const auto total   = cuvs::bench::topk_range::count<float>(a);
    a.indices          = out_ids;
    a.out_distances    = out_distance;
    cuvs::bench::topk_range::compact<float>(a);
    std::vector<int64_t> h_off(static_cast<size_t>(n_queries + 1));
    std::vector<int64_t> h_out(static_cast<size_t>(std::max<int64_t>(total, 0)));
    cuda_ok(cudaMemcpy(h_off.data(), offsets, h_off.size() * sizeof(int64_t), cudaMemcpyDefault),
            "cut");
    if (!h_out.empty()) {
      cuda_ok(cudaMemcpy(h_out.data(), out_ids, h_out.size() * sizeof(int64_t), cudaMemcpyDefault),
              "cut");
    }
    std::vector<std::vector<int64_t>> rows(static_cast<size_t>(n_queries));
    for (int64_t q = 0; q < n_queries; q++) {
      rows[q].assign(h_out.begin() + h_off[q], h_out.begin() + h_off[q + 1]);
      std::sort(rows[q].begin(), rows[q].end());
    }
    return rows;
  }
};

/** `n` stale slots: ids from `first_id`, all at distance `d`. */
auto stale(int64_t n, int64_t first_id, float d) -> slots
{
  slots s;
  for (int64_t j = 0; j < n; j++) {
    s.emplace_back(first_id + j, d);
  }
  return s;
}

struct sign_case {
  std::string name;
  /** The metric: inner product (larger is nearer) or L2. */
  bool larger_is_better = true;
  nlohmann::json search_param;
  float radius = 0;
  int64_t k    = 8;
  /** Every slot of every query before the call, and the slots the search writes. */
  std::vector<slots> before;
  std::vector<slots> written;
  /** The expected sign of the cut and slot-order check. */
  float applied  = 1;
  float detected = 1;
  /** The expected ids within the radius per query, sorted; with `exact` false, a subset of the
   * answer (the search wrote other slots too). */
  std::vector<std::vector<int64_t>> pairs;
  bool exact = true;
};

void run(const sign_case& c)
{
  const auto nq = static_cast<int64_t>(c.before.size());
  device_case dev(nq, c.k);
  dev.fill(c.before);
  cuvs::bench::detail::invalidate_candidates(
    dev.ids, dev.distances, static_cast<size_t>(nq * c.k), dev.stream);
  dev.search(c.written);
  std::vector<int64_t> h_ids;
  std::vector<float> h_d;
  dev.read(h_ids, h_d);
  const auto sign = choose_distance_sign(
    c.search_param, "cuvs_ivf_flat", c.larger_is_better, h_ids, h_d, nq, c.k, kRows);
  check(sign.applied == c.applied,
        c.name + ": the cut's sign",
        "applied " + std::to_string(sign.applied) + ", want " + std::to_string(c.applied));
  check(sign.detected == c.detected,
        c.name + ": the slot-order check",
        "detected " + std::to_string(sign.detected) + ", want " + std::to_string(c.detected));
  const auto rows = dev.cut(c.radius, c.larger_is_better, sign.applied);
  for (int64_t q = 0; q < nq; q++) {
    const auto& got  = rows[q];
    const auto& want = c.pairs[q];
    const bool ok =
      c.exact ? got == want : std::includes(got.begin(), got.end(), want.begin(), want.end());
    check(ok,
          c.name + ": the pairs of query " + std::to_string(q),
          "got " + ids_text(got) + ", want " + (c.exact ? "" : "at least ") + ids_text(want));
  }
}

void test_reset()
{
  constexpr int64_t kN = 37;
  device_case dev(1, kN);
  dev.fill({stale(kN, 0, 0.0f)});  // id 0 and distance 0: a valid row within any L2 radius
  cuvs::bench::detail::invalidate_candidates(dev.ids, dev.distances, kN, dev.stream);
  std::vector<int64_t> h_ids;
  std::vector<float> h_d;
  dev.read(h_ids, h_d);
  const bool ids_ok = std::all_of(h_ids.begin(), h_ids.end(), [](int64_t id) { return id == -1; });
  const bool d_ok   = std::all_of(h_d.begin(), h_d.end(), [](float d) { return std::isnan(d); });
  check(ids_ok, "reset: every id is -1", "first id " + std::to_string(h_ids[0]));
  check(d_ok, "reset: every distance is NaN", "first distance " + std::to_string(h_d[0]));
}

auto throws(const nlohmann::json& sp, const std::string& algo, bool larger_is_better) -> bool
{
  try {
    (void)configured_distance_sign(sp, algo, larger_is_better);
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

void test_configuration()
{
  using nlohmann::json;
  const json plain = {{"topk", 8}};
  check(configured_distance_sign(plain, "cuvs_ivf_flat", true) == 1.0f,
        "configuration: no distance_sign is +1 (inner product)");
  check(configured_distance_sign(plain, "cuvs_ivf_pq", false) == 1.0f,
        "configuration: no distance_sign is +1 (L2)");
  check(configured_distance_sign({{"topk", 8}, {"distance_sign", -1}}, "cuvs_cagra", true) == -1.0f,
        "configuration: distance_sign -1");
  check(configured_distance_sign({{"topk", 8}, {"distance_sign", 1.0}}, "cuvs_cagra", true) == 1.0f,
        "configuration: distance_sign 1.0");
  for (const auto& [label, bad] : std::vector<std::pair<std::string, json>>{
         {"2", json(2)}, {"0", json(0)}, {"\"-1\"", json("-1")}, {"true", json(true)}}) {
    check(throws({{"topk", 8}, {"distance_sign", bad}}, "cuvs_ivf_flat", true),
          "configuration: distance_sign " + label + " is refused");
  }
  // IVF-RaBitQ searches by L2 whatever the metric: under inner product only with refine.
  check(throws(plain, "cuvs_ivf_rabitq", true),
        "configuration: cuvs_ivf_rabitq without refine is refused (inner product)");
  check(throws({{"topk", 8}, {"refine", false}}, "cuvs_ivf_rabitq", true),
        "configuration: cuvs_ivf_rabitq with refine false is refused (inner product)");
  check(!throws({{"topk", 8}, {"refine", true}}, "cuvs_ivf_rabitq", true),
        "configuration: cuvs_ivf_rabitq with refine true is accepted (inner product)");
  check(!throws(plain, "cuvs_ivf_rabitq", false),
        "configuration: cuvs_ivf_rabitq without refine is accepted (L2)");
}

}  // namespace

int main()
{
  int device = 0;
  cuda_ok(cudaGetDevice(&device), "cudaGetDevice");
  std::printf("range_topk_test: device %d\n", device);

  test_reset();

  // Inner product (larger is nearer), radius 0.5: stale slots nearer than every written one.
  run({.name             = "inner product, stale slots",
       .larger_is_better = true,
       .search_param     = {{"topk", 8}},
       .radius           = 0.5f,
       .before           = {stale(8, 500, 0.95f), stale(8, 600, 0.95f)},
       .written          = {{{10, 0.8f}, {11, 0.6f}, {12, 0.3f}}, {{20, 0.9f}, {21, 0.4f}}},
       .applied          = 1,
       .detected         = 1,
       .pairs            = {{10, 11}, {20}}});

  // L2 (smaller is nearer), radius 1: the same with stale slots nearer than every written one.
  run({.name             = "L2, stale slots",
       .larger_is_better = false,
       .search_param     = {{"topk", 8}},
       .radius           = 1.0f,
       .before           = {stale(8, 500, 0.05f), stale(8, 600, 0.05f)},
       .written          = {{{30, 0.2f}, {31, 0.5f}, {32, 1.5f}}, {{40, 0.7f}, {41, 2.0f}}},
       .applied          = 1,
       .detected         = 1,
       .pairs            = {{30, 31}, {40}}});

  // The search itself writes every slot, the last ones from its own scratch (dataset ids, distances
  // out of order): the slot-order check is wrong, the sign of the cut is not.
  run({.name             = "inner product, slots the search fills out of order",
       .larger_is_better = true,
       .search_param     = {{"topk", 8}},
       .radius           = 0.5f,
       .k                = 4,
       .before           = {stale(4, 500, 0.95f)},
       .written          = {{{10, 0.8f}, {11, 0.6f}, {700, 0.97f}, {701, 0.97f}}},
       .applied          = 1,
       .detected         = -1,
       .pairs            = {{10, 11}},
       .exact            = false});

  // An algorithm that returns negated similarities, declared by distance_sign -1.
  run({.name             = "negated inner product, distance_sign -1",
       .larger_is_better = true,
       .search_param     = {{"topk", 8}, {"distance_sign", -1}},
       .radius           = 0.5f,
       .before           = {stale(8, 500, -0.95f)},
       .written          = {{{10, -0.8f}, {11, -0.6f}, {12, -0.3f}}},
       .applied          = -1,
       .detected         = -1,
       .pairs            = {{10, 11}}});

  test_configuration();

  std::printf("range_topk_test: %d checks, %d failed\n", n_checks, n_failed);
  return n_failed == 0 ? 0 : 1;
}
