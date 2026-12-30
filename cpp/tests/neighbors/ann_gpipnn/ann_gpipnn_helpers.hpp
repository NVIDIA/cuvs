/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/gpipnn.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/resources.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda/stream>
#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace cuvs::neighbors::experimental::gpipnn::test_helpers {

using id_t = uint32_t;

inline constexpr uint64_t kInvalidKey = ~uint64_t{0};
inline constexpr int64_t kMaxSelectK  = 32;
inline constexpr int kFusedK          = 4;

struct carve_stats {
  int64_t rounds_run     = 0;
  int64_t chopped_runs   = 0;
  int64_t merged_runs    = 0;
  int64_t oversized_left = 0;
};

struct runs {
  rmm::device_uvector<id_t> members;
  rmm::device_uvector<int64_t> offsets;
  std::vector<int64_t> h_offsets;
  std::vector<int64_t> h_bucket;

  explicit runs(cuda::stream_ref stream) : members(0, stream), offsets(0, stream) {}

  [[nodiscard]] auto count() const -> int64_t
  {
    return h_offsets.empty() ? 0 : static_cast<int64_t>(h_offsets.size()) - 1;
  }
  [[nodiscard]] auto size_of(int64_t r) const -> int64_t { return h_offsets[r + 1] - h_offsets[r]; }
  [[nodiscard]] auto total() const -> int64_t { return h_offsets.empty() ? 0 : h_offsets.back(); }
};

struct edge_records {
  rmm::device_uvector<uint64_t> keys;
  rmm::device_uvector<id_t> targets;
  int64_t n_valid;

  explicit edge_records(cuda::stream_ref stream) : keys(0, stream), targets(0, stream), n_valid(0)
  {
  }
};

struct accumulator {
  rmm::device_uvector<id_t> ids;
  rmm::device_uvector<float> dists;
  rmm::device_uvector<uint32_t> counts;
  int64_t l_max;

  accumulator(cuda::stream_ref stream, int64_t n_rows, int64_t l)
    : ids(n_rows * l, stream), dists(n_rows * l, stream), counts(n_rows, stream), l_max(l)
  {
  }
};

struct segment {
  int64_t query_begin;
  int64_t query_count;
  int64_t cand_begin;
  int64_t cand_count;
};

struct fused_plan {
  std::vector<segment> fused;
  std::vector<int64_t> batched;
  int block_m = 0;
};

struct scoring_operand_data {
  rmm::device_uvector<half> data;
  rmm::device_uvector<float> norms;
  int64_t n_rows;
  int64_t dim;

  [[nodiscard]] auto view() const
  {
    return raft::make_device_matrix_view<const half, int64_t, raft::row_major>(
      data.data(), n_rows, dim);
  }
  [[nodiscard]] auto norms_view() const
  {
    return raft::make_device_vector_view<const float, int64_t>(norms.data(), n_rows);
  }
};

template <typename T>
auto make_scoring_operand(raft::resources const& res, const T* dataset, int64_t n, int64_t d)
  -> scoring_operand_data;

void cast_to_half(raft::resources const& res, const float* src, half* dst, int64_t n);

auto ball_carve(raft::resources const& res,
                raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                raft::device_vector_view<const float, int64_t> norms,
                const index_params& params,
                carve_stats& stats) -> runs;

auto leaf_pick_range(raft::resources const& res,
                     raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                     raft::device_vector_view<const float, int64_t> norms,
                     runs& leaves,
                     int64_t k,
                     int64_t begin,
                     int64_t end) -> edge_records;

auto hash_prune_all(raft::resources const& res,
                    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                    edge_records& records,
                    const index_params& params) -> accumulator;

void set_layout(raft::resources const& res,
                runs& r,
                std::vector<int64_t>&& offsets,
                std::vector<int64_t>&& bucket);

void merge_undersized(
  raft::resources const& res, runs& r, int64_t min_size, int64_t max_size, int64_t& merged);

auto plan_fused_segments(const half* dataset,
                         int64_t dim,
                         int64_t k,
                         bool same_ids,
                         const std::vector<segment>& segments) -> fused_plan;

void segmented_topk(raft::resources const& res,
                    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                    raft::device_vector_view<const float, int64_t> norms,
                    raft::device_vector_view<const id_t, int64_t> query_ids,
                    raft::device_vector_view<const id_t, int64_t> cand_ids,
                    const std::vector<segment>& segments,
                    int64_t k,
                    bool exclude_self,
                    raft::device_matrix_view<id_t, int64_t, raft::row_major> out_ids,
                    raft::device_matrix_view<float, int64_t, raft::row_major> out_dists,
                    raft::device_matrix_view<id_t, int64_t, raft::row_major> out_slots);

template <typename DataT>
void fill_test_data(raft::resources const& res,
                    DataT* database,
                    int64_t n_db,
                    DataT* queries,
                    int64_t n_q,
                    double data_scale);

void fill_uniform_u32(raft::resources const& res,
                      uint32_t* out,
                      std::size_t n,
                      uint32_t min_val,
                      uint32_t max_val,
                      uint64_t seed);

template <typename DistanceT, typename DataT, typename IdxT>
void run_naive_knn(raft::resources const& res,
                   DistanceT* dist_topk,
                   IdxT* indices_topk,
                   const DataT* x,
                   const DataT* y,
                   std::size_t n_inputs,
                   std::size_t input_len,
                   std::size_t dim,
                   uint32_t k,
                   cuvs::distance::DistanceType type);

}  // namespace cuvs::neighbors::experimental::gpipnn::test_helpers
