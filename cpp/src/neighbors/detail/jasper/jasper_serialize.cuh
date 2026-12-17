/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../../util/serialize_validation.hpp"
#include "jasper_types.cuh"

#include <cuvs/neighbors/jasper.hpp>
#include <cuvs/util/numpy_dtype.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>

#include <rmm/exec_policy.hpp>

#include <thrust/functional.h>
#include <thrust/transform_reduce.h>

#include <cstdint>
#include <fstream>
#include <string>

namespace cuvs::neighbors::jasper::detail {

/**
 * Layout:
 *   char[4]  dtype ("<f2")
 *   int      version
 *   metric, dim, graph_degree, n_slots, n_deleted, next_id, medoid   (numpy scalars)
 *   dataset      [n_slots, padded_dim]   half
 *   graph        [n_slots, graph_degree] uint32
 *   graph_dists  [n_slots, graph_degree] uint16 (bfloat16 bits)
 *   degrees      [n_slots]               uint8
 *   slot_ids     [n_slots]               uint32
 *   tombstones   [ceil(n_slots / 32)]    uint32
 * Capacity is not stored; a deserialized index has capacity n_slots.
 */
inline constexpr int kSerializationVersion = 1;

struct popcount_op {
  __device__ auto operator()(uint32_t w) const -> int64_t { return __popc(w); }
};

template <typename IndexT>
void serialize(raft::resources const& res, std::ostream& os, const IndexT& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::serialize");
  using A           = index_access;
  const int64_t n   = A::n_slots(idx);
  const int64_t pd  = A::dataset(idx).extent(1);
  const int64_t deg = idx.graph_degree();

  std::string dtype_string = cuvs::util::detail::numpy_dtype_string<half>();
  dtype_string.resize(4);
  os << dtype_string;
  raft::serialize_scalar(res, os, kSerializationVersion);
  raft::serialize_scalar(res, os, idx.metric());
  raft::serialize_scalar(res, os, idx.dim());
  raft::serialize_scalar(res, os, idx.graph_degree());
  raft::serialize_scalar(res, os, A::n_slots(idx));
  raft::serialize_scalar(res, os, A::n_deleted(idx));
  raft::serialize_scalar(res, os, idx.next_id());
  raft::serialize_scalar(res, os, idx.medoid());

  raft::serialize_mdspan(
    res,
    os,
    raft::make_device_matrix_view<const half, int64_t>(A::dataset(idx).data_handle(), n, pd));
  raft::serialize_mdspan(
    res,
    os,
    raft::make_device_matrix_view<const uint32_t, int64_t>(A::graph(idx).data_handle(), n, deg));
  raft::serialize_mdspan(res,
                         os,
                         raft::make_device_matrix_view<const uint16_t, int64_t>(
                           A::graph_dists(idx).data_handle(), n, deg));
  raft::serialize_mdspan(
    res,
    os,
    raft::make_device_vector_view<const uint8_t, int64_t>(A::degrees(idx).data_handle(), n));
  raft::serialize_mdspan(
    res,
    os,
    raft::make_device_vector_view<const uint32_t, int64_t>(A::slot_ids(idx).data_handle(), n));
  raft::serialize_mdspan(res,
                         os,
                         raft::make_device_vector_view<const uint32_t, int64_t>(
                           A::tombstones(idx).data_handle(), tombstone_words(n)));
}

template <typename IndexT>
void serialize(raft::resources const& res, const std::string& filename, const IndexT& idx)
{
  std::ofstream of(filename, std::ios::out | std::ios::binary);
  RAFT_EXPECTS(of, "Jasper serialize: cannot open %s for writing", filename.c_str());
  serialize(res, of, idx);
  of.close();
  RAFT_EXPECTS(of, "Jasper serialize: error writing %s", filename.c_str());
}

template <typename IndexT>
void deserialize(raft::resources const& res, std::istream& is, IndexT& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("jasper::deserialize");
  using A = index_access;

  char dtype_string[4];
  RAFT_EXPECTS(is.read(dtype_string, 4), "Jasper deserialize: failed to read the dtype prefix");
  RAFT_EXPECTS(cuvs::util::validate_serialized_dtype<half>(dtype_string, sizeof(dtype_string)),
               "Jasper deserialize: the serialized index does not hold half data");
  const auto version = raft::deserialize_scalar<int>(res, is);
  RAFT_EXPECTS(version == kSerializationVersion,
               "Jasper deserialize: serialization version mismatch, expected %d, got %d",
               kSerializationVersion,
               version);

  const auto metric       = raft::deserialize_scalar<cuvs::distance::DistanceType>(res, is);
  const auto dim          = raft::deserialize_scalar<uint32_t>(res, is);
  const auto graph_degree = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_slots      = raft::deserialize_scalar<int64_t>(res, is);
  const auto n_deleted    = raft::deserialize_scalar<int64_t>(res, is);
  const auto next_id      = raft::deserialize_scalar<uint32_t>(res, is);
  const auto medoid       = raft::deserialize_scalar<uint32_t>(res, is);

  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct,
               "Jasper deserialize: invalid metric %d",
               static_cast<int>(metric));
  RAFT_EXPECTS(dim > 0, "Jasper deserialize: invalid dim");
  RAFT_EXPECTS(graph_degree == 16 || graph_degree == 32 || graph_degree == 64,
               "Jasper deserialize: invalid graph_degree %u",
               graph_degree);
  RAFT_EXPECTS(n_slots >= 0 && static_cast<uint64_t>(n_slots) <= kMaxSlots,
               "Jasper deserialize: invalid slot count");
  RAFT_EXPECTS(n_deleted >= 0 && n_deleted <= n_slots, "Jasper deserialize: invalid deleted count");
  RAFT_EXPECTS(static_cast<int64_t>(next_id) >= n_slots, "Jasper deserialize: invalid next_id");
  RAFT_EXPECTS(n_slots == 0 || static_cast<int64_t>(medoid) < n_slots,
               "Jasper deserialize: invalid medoid");

  IndexT result(res, metric);
  A::dim(result)          = dim;
  A::graph_degree(result) = graph_degree;
  resize_storage(res, result, n_slots);

  const int64_t pd = A::dataset(result).extent(1);
  auto dataset =
    raft::make_device_matrix_view<half, int64_t>(A::dataset(result).data_handle(), n_slots, pd);
  auto graph = raft::make_device_matrix_view<uint32_t, int64_t>(
    A::graph(result).data_handle(), n_slots, graph_degree);
  auto graph_dists = raft::make_device_matrix_view<uint16_t, int64_t>(
    A::graph_dists(result).data_handle(), n_slots, graph_degree);
  auto degrees =
    raft::make_device_vector_view<uint8_t, int64_t>(A::degrees(result).data_handle(), n_slots);
  auto slot_ids =
    raft::make_device_vector_view<uint32_t, int64_t>(A::slot_ids(result).data_handle(), n_slots);
  auto tombstones = raft::make_device_vector_view<uint32_t, int64_t>(
    A::tombstones(result).data_handle(), tombstone_words(n_slots));
  raft::deserialize_mdspan(res, is, dataset);
  raft::deserialize_mdspan(res, is, graph);
  raft::deserialize_mdspan(res, is, graph_dists);
  raft::deserialize_mdspan(res, is, degrees);
  raft::deserialize_mdspan(res, is, slot_ids);
  raft::deserialize_mdspan(res, is, tombstones);

  // The rest of the library relies on bits past n_slots being zero and on the bit count matching
  // n_deleted, so do not trust the file for either.
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  if (n_slots % 32 != 0) {
    clear_tombstone_range_kernel<<<1, 32, 0, stream>>>(
      A::tombstones(result).data_handle(), n_slots, tombstone_words(n_slots) * 32);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  }
  const auto n_set = thrust::transform_reduce(
    rmm::exec_policy_nosync(stream, raft::resource::get_workspace_resource_ref(res)),
    A::tombstones(result).data_handle(),
    A::tombstones(result).data_handle() + tombstone_words(n_slots),
    popcount_op{},
    int64_t{0},
    thrust::plus<int64_t>{});
  RAFT_EXPECTS(n_set == n_deleted,
               "Jasper deserialize: %ld tombstones are set but the header says %ld",
               static_cast<long>(n_set),
               static_cast<long>(n_deleted));

  A::n_slots(result)   = n_slots;
  A::n_deleted(result) = n_deleted;
  A::next_id(result)   = next_id;
  A::medoid(result)    = medoid;
  idx                  = std::move(result);
}

template <typename IndexT>
void deserialize(raft::resources const& res, const std::string& filename, IndexT& idx)
{
  std::ifstream is(filename, std::ios::in | std::ios::binary);
  RAFT_EXPECTS(is, "Jasper deserialize: cannot open %s", filename.c_str());
  deserialize(res, is, idx);
}

}  // namespace cuvs::neighbors::jasper::detail
