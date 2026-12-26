/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "ann_gpipnn_helpers.hpp"

#include "../naive_knn.cuh"

#include "../../../src/neighbors/detail/gpipnn/gpipnn_build.cuh"

#include <raft/core/resource/cuda_stream.hpp>
#include <raft/linalg/map.cuh>
#include <raft/random/rng.cuh>

#include <type_traits>
#include <utility>

namespace cuvs::neighbors::experimental::gpipnn::test_helpers {

static_assert(std::is_same_v<id_t, detail::id_t>);
static_assert(kInvalidKey == detail::kInvalidKey);
static_assert(kMaxSelectK == detail::kMaxSelectK);
static_assert(kFusedK == detail::kFusedK);

namespace {

template <typename T>
struct narrow_to_int_op {
  int offset;

  __device__ auto operator()(uint32_t v) const -> T
  {
    return static_cast<T>(static_cast<int>(v % 256u) + offset);
  }
};

auto to_detail_runs(runs& src, cuda::stream_ref stream) -> detail::runs
{
  detail::runs dst(stream);
  dst.members   = std::move(src.members);
  dst.offsets   = std::move(src.offsets);
  dst.h_offsets = std::move(src.h_offsets);
  dst.h_bucket  = std::move(src.h_bucket);
  return dst;
}

auto from_detail_runs(detail::runs&& src, cuda::stream_ref stream) -> runs
{
  runs dst(stream);
  dst.members   = std::move(src.members);
  dst.offsets   = std::move(src.offsets);
  dst.h_offsets = std::move(src.h_offsets);
  dst.h_bucket  = std::move(src.h_bucket);
  return dst;
}

auto to_detail_segments(const std::vector<segment>& segs) -> std::vector<detail::segment>
{
  std::vector<detail::segment> out;
  out.reserve(segs.size());
  for (const auto& s : segs) {
    out.push_back(detail::segment{s.query_begin, s.query_count, s.cand_begin, s.cand_count});
  }
  return out;
}

}  // namespace

template <typename T>
auto make_scoring_operand(raft::resources const& res, const T* dataset, int64_t n, int64_t d)
  -> scoring_operand_data
{
  auto stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<half> data(n * d, stream);
  rmm::device_uvector<float> norms(n, stream);
  detail::cast_to_half(res, dataset, data.data(), n * d);
  detail::row_norms(data.data(), n, d, norms.data(), stream.get());
  raft::resource::sync_stream(res);
  return scoring_operand_data{std::move(data), std::move(norms), n, d};
}

void cast_to_half(raft::resources const& res, const float* src, half* dst, int64_t n)
{
  detail::cast_to_half(res, src, dst, n);
}

auto ball_carve(raft::resources const& res,
                raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                raft::device_vector_view<const float, int64_t> norms,
                const index_params& params,
                carve_stats& stats) -> runs
{
  detail::carve_stats d_stats;
  auto d_runs          = detail::ball_carve(res, dataset, norms, params, d_stats);
  stats.rounds_run     = d_stats.rounds_run;
  stats.chopped_runs   = d_stats.chopped_runs;
  stats.merged_runs    = d_stats.merged_runs;
  stats.oversized_left = d_stats.oversized_left;
  return from_detail_runs(std::move(d_runs), raft::resource::get_cuda_stream(res));
}

auto leaf_pick_range(raft::resources const& res,
                     raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                     raft::device_vector_view<const float, int64_t> norms,
                     runs& leaves,
                     int64_t k,
                     int64_t begin,
                     int64_t end) -> edge_records
{
  auto stream    = raft::resource::get_cuda_stream(res);
  auto d_leaves  = to_detail_runs(leaves, stream);
  auto d_records = detail::leaf_pick_range(res, dataset, norms, d_leaves, k, begin, end);
  leaves         = from_detail_runs(std::move(d_leaves), stream);

  edge_records out(stream);
  out.keys    = std::move(d_records.keys);
  out.targets = std::move(d_records.targets);
  out.n_valid = d_records.n_valid;
  return out;
}

auto hash_prune_all(raft::resources const& res,
                    raft::device_matrix_view<const half, int64_t, raft::row_major> dataset,
                    edge_records& records,
                    const index_params& params) -> accumulator
{
  auto stream          = raft::resource::get_cuda_stream(res);
  const int64_t n_rows = dataset.extent(0);
  const auto hash_bits = static_cast<int32_t>(params.hash_bits);

  detail::edge_records d_records(stream);
  d_records.keys    = std::move(records.keys);
  d_records.targets = std::move(records.targets);
  d_records.n_valid = records.n_valid;

  auto d_acc    = detail::make_accumulator(res, n_rows, params.max_candidates);
  auto sketches = detail::compute_sketches(res, dataset, hash_bits, params.seed + 7);
  rmm::device_uvector<int64_t> row_begin(n_rows + 1, stream.get());
  detail::hash_prune_merge(
    res,
    raft::make_device_vector_view<const float, int64_t>(sketches.data(), n_rows * hash_bits),
    d_records,
    params,
    row_begin,
    d_acc);
  d_acc.release_hashes(stream.get());

  records.keys    = std::move(d_records.keys);
  records.targets = std::move(d_records.targets);
  records.n_valid = d_records.n_valid;

  accumulator out(stream, 0, d_acc.l_max);
  out.ids    = std::move(d_acc.ids);
  out.dists  = std::move(d_acc.dists);
  out.counts = std::move(d_acc.counts);
  return out;
}

void set_layout(raft::resources const& res,
                runs& r,
                std::vector<int64_t>&& offsets,
                std::vector<int64_t>&& bucket)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto d_r    = to_detail_runs(r, stream);
  detail::set_layout(res, d_r, std::move(offsets), std::move(bucket));
  r = from_detail_runs(std::move(d_r), stream);
}

void merge_undersized(
  raft::resources const& res, runs& r, int64_t min_size, int64_t max_size, int64_t& merged)
{
  auto stream = raft::resource::get_cuda_stream(res);
  auto d_r    = to_detail_runs(r, stream);
  detail::merge_undersized(res, d_r, min_size, max_size, merged);
  r = from_detail_runs(std::move(d_r), stream);
}

auto plan_fused_segments(const half* dataset,
                         int64_t dim,
                         int64_t k,
                         bool same_ids,
                         const std::vector<segment>& segments) -> fused_plan
{
  auto d_segs = to_detail_segments(segments);
  auto d_plan = detail::plan_fused_segments(dataset, dim, k, same_ids, d_segs);
  fused_plan out;
  out.fused.reserve(d_plan.fused.size());
  for (const auto& s : d_plan.fused) {
    out.fused.push_back(segment{s.query_begin, s.query_count, s.cand_begin, s.cand_count});
  }
  out.batched = std::move(d_plan.batched);
  out.block_m = d_plan.block_m;
  return out;
}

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
                    raft::device_matrix_view<id_t, int64_t, raft::row_major> out_slots)
{
  auto d_segs = to_detail_segments(segments);
  detail::segmented_topk(res,
                         dataset,
                         norms,
                         query_ids,
                         cand_ids,
                         d_segs,
                         k,
                         exclude_self,
                         out_ids,
                         out_dists,
                         out_slots);
}

template <typename DataT>
void fill_test_data(raft::resources const& res,
                    DataT* database,
                    int64_t n_db,
                    DataT* queries,
                    int64_t n_q,
                    double data_scale)
{
  auto stream = raft::resource::get_cuda_stream(res);
  raft::random::RngState r(1234ULL);
  const auto mean   = static_cast<float>(0.1 * data_scale);
  const auto stddev = static_cast<float>(2.0 * data_scale);
  if constexpr (std::is_same_v<DataT, float>) {
    raft::random::normal(res, r, database, n_db, mean, stddev);
    raft::random::normal(res, r, queries, n_q, mean, stddev);
  } else if constexpr (std::is_same_v<DataT, half>) {
    rmm::device_uvector<float> db_f32(n_db, stream);
    rmm::device_uvector<float> q_f32(n_q, stream);
    raft::random::normal(res, r, db_f32.data(), n_db, mean, stddev);
    raft::random::normal(res, r, q_f32.data(), n_q, mean, stddev);
    detail::cast_to_half(res, db_f32.data(), database, n_db);
    detail::cast_to_half(res, q_f32.data(), queries, n_q);
  } else {
    rmm::device_uvector<uint32_t> db_raw(n_db, stream);
    rmm::device_uvector<uint32_t> q_raw(n_q, stream);
    raft::random::uniformInt<uint32_t>(res, r, db_raw.data(), n_db, 0u, 256u);
    raft::random::uniformInt<uint32_t>(res, r, q_raw.data(), n_q, 0u, 256u);
    const narrow_to_int_op<DataT> narrow{std::is_signed_v<DataT> ? -128 : 0};
    raft::linalg::map(res,
                      raft::make_device_vector_view<DataT, int64_t>(database, n_db),
                      narrow,
                      raft::make_device_vector_view<const uint32_t, int64_t>(db_raw.data(), n_db));
    raft::linalg::map(res,
                      raft::make_device_vector_view<DataT, int64_t>(queries, n_q),
                      narrow,
                      raft::make_device_vector_view<const uint32_t, int64_t>(q_raw.data(), n_q));
  }
}

void fill_uniform_u32(raft::resources const& res,
                      uint32_t* out,
                      std::size_t n,
                      uint32_t min_val,
                      uint32_t max_val,
                      uint64_t seed)
{
  raft::random::RngState r(seed);
  raft::random::uniformInt<uint32_t>(res, r, out, n, min_val, max_val);
}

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
                   cuvs::distance::DistanceType type)
{
  cuvs::neighbors::naive_knn<DistanceT, DataT, IdxT>(
    res, dist_topk, indices_topk, x, y, n_inputs, input_len, dim, k, type);
}

template auto make_scoring_operand<float>(raft::resources const&, const float*, int64_t, int64_t)
  -> scoring_operand_data;
template auto make_scoring_operand<half>(raft::resources const&, const half*, int64_t, int64_t)
  -> scoring_operand_data;
template auto make_scoring_operand<int8_t>(raft::resources const&, const int8_t*, int64_t, int64_t)
  -> scoring_operand_data;

template void fill_test_data<float>(
  raft::resources const&, float*, int64_t, float*, int64_t, double);
template void fill_test_data<half>(raft::resources const&, half*, int64_t, half*, int64_t, double);
template void fill_test_data<int8_t>(
  raft::resources const&, int8_t*, int64_t, int8_t*, int64_t, double);

template void run_naive_knn<float, float, uint32_t>(raft::resources const&,
                                                    float*,
                                                    uint32_t*,
                                                    const float*,
                                                    const float*,
                                                    std::size_t,
                                                    std::size_t,
                                                    std::size_t,
                                                    uint32_t,
                                                    cuvs::distance::DistanceType);
template void run_naive_knn<float, half, uint32_t>(raft::resources const&,
                                                   float*,
                                                   uint32_t*,
                                                   const half*,
                                                   const half*,
                                                   std::size_t,
                                                   std::size_t,
                                                   std::size_t,
                                                   uint32_t,
                                                   cuvs::distance::DistanceType);
template void run_naive_knn<float, int8_t, uint32_t>(raft::resources const&,
                                                     float*,
                                                     uint32_t*,
                                                     const int8_t*,
                                                     const int8_t*,
                                                     std::size_t,
                                                     std::size_t,
                                                     std::size_t,
                                                     uint32_t,
                                                     cuvs::distance::DistanceType);

}  // namespace cuvs::neighbors::experimental::gpipnn::test_helpers
