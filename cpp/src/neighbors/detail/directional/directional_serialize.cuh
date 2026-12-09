/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../core/nvtx.hpp"
#include "../../../util/serialize_validation.hpp"
#include "directional_types.cuh"

#include <cuvs/neighbors/directional.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <cuvs/util/numpy_dtype.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdspan.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/core/serialize.hpp>

#include <cstdint>
#include <fstream>
#include <string>

namespace cuvs::neighbors::experimental::directional::detail {

/**
 * Layout:
 *   char[4]  dtype of T ("<f4" or "<f2")
 *   int      version
 *   metric, dim, k_ranks, n_rows, graph_degree, medoid                    (numpy scalars)
 *   rotator kind (int), rotator padded_dim (int64)
 *   rotation_matrix rows, cols (int64), then the matrix if non-empty  float
 *   flip_bits length (int64), then the bits if non-empty               uint8
 *   rotated dataset [n_rows, padded_dim]                     T
 *   graph           [n_rows, graph_degree]                   uint32
 *   edge_codes      [n_rows, code_words * graph_degree]      uint32
 *   edge_rescale    [n_rows, graph_degree]                   half
 *   edge_mag_sq     [n_rows, graph_degree]                   uint16 (bfloat16 bits)
 */
inline constexpr int kSerializationVersion = 1;

/**
 * Write one array of the index. A pinned array is written straight from host memory; a device
 * array goes through a host copy.
 */
template <typename E>
void write_array(raft::resources const& res,
                 std::ostream& os,
                 raft::device_matrix_view<const E, int64_t, raft::row_major> v,
                 raft::memory_type mt)
{
  if (mt == raft::memory_type::pinned) {
    raft::serialize_mdspan(
      res,
      os,
      raft::make_host_matrix_view<const E, int64_t>(v.data_handle(), v.extent(0), v.extent(1)));
  } else {
    raft::serialize_mdspan(res, os, v);
  }
}

/** Read one array of the index, straight into host memory if the array is pinned. */
template <typename E>
void read_array(raft::resources const& res,
                std::istream& is,
                raft::device_matrix<E, int64_t, raft::row_major>& a,
                raft::memory_type mt)
{
  if (mt == raft::memory_type::pinned) {
    auto v = raft::make_host_matrix_view<E, int64_t>(a.data_handle(), a.extent(0), a.extent(1));
    raft::deserialize_mdspan(res, is, v);
  } else {
    auto v = a.view();
    raft::deserialize_mdspan(res, is, v);
  }
}

template <typename T>
void serialize(raft::resources const& res, std::ostream& os, const index<T, uint32_t>& idx)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("directional::serialize");
  const auto& rot = idx.rotator();

  std::string dtype_string = cuvs::util::detail::numpy_dtype_string<T>();
  dtype_string.resize(4);
  os << dtype_string;
  raft::serialize_scalar(res, os, kSerializationVersion);
  raft::serialize_scalar(res, os, idx.metric());
  raft::serialize_scalar(res, os, idx.dim());
  raft::serialize_scalar(res, os, idx.k_ranks());
  raft::serialize_scalar(res, os, static_cast<int64_t>(idx.size()));
  raft::serialize_scalar(res, os, idx.graph_degree());
  raft::serialize_scalar(res, os, idx.medoid());

  raft::serialize_scalar(res, os, static_cast<int>(rot.kind));
  raft::serialize_scalar(res, os, rot.padded_dim);
  raft::serialize_scalar(res, os, rot.rotation_matrix.extent(0));
  raft::serialize_scalar(res, os, rot.rotation_matrix.extent(1));
  if (rot.rotation_matrix.size() > 0) {
    raft::serialize_mdspan(res, os, rot.rotation_matrix.view());
  }
  raft::serialize_scalar(res, os, rot.flip_bits.extent(0));
  if (rot.flip_bits.size() > 0) { raft::serialize_mdspan(res, os, rot.flip_bits.view()); }

  // Kernels on the stream may still be writing a pinned index; the host reads it directly.
  raft::resource::sync_stream(res);
  const auto mt = idx.memory_type();
  write_array(res, os, idx.rotated_dataset(), mt);
  write_array(res, os, idx.graph(), mt);
  write_array(res, os, idx.edge_codes(), mt);
  write_array(res, os, idx.edge_rescale(), mt);
  write_array(res, os, idx.edge_mag_sq(), mt);
}

template <typename T>
void serialize(raft::resources const& res,
               const std::string& filename,
               const index<T, uint32_t>& idx)
{
  std::ofstream of(filename, std::ios::out | std::ios::binary);
  RAFT_EXPECTS(of, "directional::serialize: cannot open %s for writing", filename.c_str());
  serialize(res, of, idx);
  of.close();
  RAFT_EXPECTS(of, "directional::serialize: error writing %s", filename.c_str());
}

template <typename T>
void deserialize(raft::resources const& res,
                 std::istream& is,
                 index<T, uint32_t>& idx,
                 raft::memory_type mt)
{
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope("directional::deserialize");
  namespace rabitq = cuvs::preprocessing::quantize::rabitq;
  using A          = index_access;
  RAFT_EXPECTS(is_supported_memory_type(mt),
               "directional::deserialize: memory_type must be raft::memory_type::device or "
               "raft::memory_type::pinned (got %d)",
               static_cast<int>(mt));

  char dtype_string[4];
  RAFT_EXPECTS(is.read(dtype_string, 4),
               "directional::deserialize: failed to read the dtype prefix");
  RAFT_EXPECTS(cuvs::util::validate_serialized_dtype<T>(dtype_string, sizeof(dtype_string)),
               "directional::deserialize: the serialized index holds a different data type");
  const auto version = raft::deserialize_scalar<int>(res, is);
  RAFT_EXPECTS(version == kSerializationVersion,
               "directional::deserialize: serialization version mismatch, expected %d, got %d",
               kSerializationVersion,
               version);

  const auto metric       = raft::deserialize_scalar<cuvs::distance::DistanceType>(res, is);
  const auto dim          = raft::deserialize_scalar<uint32_t>(res, is);
  const auto k_ranks      = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_rows       = raft::deserialize_scalar<int64_t>(res, is);
  const auto graph_degree = raft::deserialize_scalar<uint32_t>(res, is);
  const auto medoid       = raft::deserialize_scalar<uint32_t>(res, is);

  const auto rot_kind = raft::deserialize_scalar<int>(res, is);
  const auto rot_pd   = raft::deserialize_scalar<int64_t>(res, is);
  const auto rm_rows  = raft::deserialize_scalar<int64_t>(res, is);
  const auto rm_cols  = raft::deserialize_scalar<int64_t>(res, is);

  RAFT_EXPECTS(metric == cuvs::distance::DistanceType::L2Expanded ||
                 metric == cuvs::distance::DistanceType::InnerProduct,
               "directional::deserialize: invalid metric %d",
               static_cast<int>(metric));
  RAFT_EXPECTS(dim > 0, "directional::deserialize: invalid dim");
  RAFT_EXPECTS(is_supported_k_ranks(k_ranks), "directional::deserialize: invalid k_ranks");
  RAFT_EXPECTS(n_rows > 0 && n_rows <= kMaxRows, "directional::deserialize: invalid row count");
  RAFT_EXPECTS(is_supported_degree(graph_degree),
               "directional::deserialize: invalid graph_degree %u",
               graph_degree);
  RAFT_EXPECTS(static_cast<int64_t>(medoid) < n_rows, "directional::deserialize: invalid medoid");
  RAFT_EXPECTS(rot_kind == static_cast<int>(rabitq::rotator_kind::matmul) ||
                 rot_kind == static_cast<int>(rabitq::rotator_kind::fht_kac),
               "directional::deserialize: invalid rotator kind %d",
               rot_kind);
  RAFT_EXPECTS(rot_pd >= dim && rot_pd % 32 == 0 && rot_pd - dim < 32,
               "directional::deserialize: invalid rotator padded_dim");
  const auto kind = static_cast<rabitq::rotator_kind>(rot_kind);
  if (kind == rabitq::rotator_kind::matmul) {
    RAFT_EXPECTS(rm_rows == rot_pd && rm_cols == rot_pd,
                 "directional::deserialize: invalid rotation matrix shape");
  } else {
    RAFT_EXPECTS(rm_rows == 0 && rm_cols == 0,
                 "directional::deserialize: unexpected rotation matrix for an fht_kac rotator");
  }

  index<T, uint32_t> result(res, metric);
  A::dim(result)         = dim;
  A::k_ranks(result)     = k_ranks;
  A::medoid(result)      = medoid;
  A::memory_type(result) = mt;

  auto& rot           = A::rotator(result);
  rot.kind            = kind;
  rot.padded_dim      = rot_pd;
  rot.rotation_matrix = raft::make_device_matrix<float, int64_t>(res, rm_rows, rm_cols);
  if (rot.rotation_matrix.size() > 0) {
    auto view = rot.rotation_matrix.view();
    raft::deserialize_mdspan(res, is, view);
  }
  const auto n_flip = raft::deserialize_scalar<int64_t>(res, is);
  if (kind == rabitq::rotator_kind::fht_kac) {
    // Four Kac's-walk passes of one sign bit per padded dimension.
    RAFT_EXPECTS(n_flip == 4 * rot_pd / 8, "directional::deserialize: invalid flip_bits length");
  } else {
    RAFT_EXPECTS(n_flip == 0,
                 "directional::deserialize: unexpected flip_bits for a matmul rotator");
  }
  rot.flip_bits = raft::make_device_vector<uint8_t, int64_t>(res, n_flip);
  if (n_flip > 0) {
    auto view = rot.flip_bits.view();
    raft::deserialize_mdspan(res, is, view);
  }

  const int64_t deg       = graph_degree;
  const int64_t n_words   = int64_t{8} * k_ranks / 32;
  A::dataset(result)      = make_index_matrix<T>(res, mt, n_rows, rot_pd);
  A::graph(result)        = make_index_matrix<uint32_t>(res, mt, n_rows, deg);
  A::edge_codes(result)   = make_index_matrix<uint32_t>(res, mt, n_rows, n_words * deg);
  A::edge_rescale(result) = make_index_matrix<half>(res, mt, n_rows, deg);
  A::edge_mag_sq(result)  = make_index_matrix<uint16_t>(res, mt, n_rows, deg);
  read_array(res, is, A::dataset(result), mt);
  read_array(res, is, A::graph(result), mt);
  read_array(res, is, A::edge_codes(result), mt);
  read_array(res, is, A::edge_rescale(result), mt);
  read_array(res, is, A::edge_mag_sq(result), mt);
  // The device path copies on the stream; finish before the caller searches on another stream.
  raft::resource::sync_stream(res);

  idx = std::move(result);
}

template <typename T>
void deserialize(raft::resources const& res,
                 const std::string& filename,
                 index<T, uint32_t>& idx,
                 raft::memory_type mt)
{
  std::ifstream is(filename, std::ios::in | std::ios::binary);
  RAFT_EXPECTS(is, "directional::deserialize: cannot open %s", filename.c_str());
  deserialize(res, is, idx, mt);
}

}  // namespace cuvs::neighbors::experimental::directional::detail
