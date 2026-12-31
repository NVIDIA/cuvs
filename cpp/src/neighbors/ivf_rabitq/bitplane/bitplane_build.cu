/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "build.cuh"
#include "codes.cuh"
#include "level_file.cuh"
#include "row_order.cuh"
#include "serialize.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fstream>

namespace cuvs::neighbors::ivf_rabitq {

#define CUVS_INST_IVF_RABITQ_BITPLANE_BUILD(T)                                             \
  auto build(raft::resources const& res,                                                   \
             const bitplane_index_params& params,                                          \
             raft::device_matrix_view<const T, int64_t, raft::row_major> dataset)          \
    -> bitplane_index<T, int64_t>                                                          \
  {                                                                                        \
    return detail::bitplane::build<T>(                                                     \
      res, params, dataset.data_handle(), dataset.extent(0), dataset.extent(1), false);    \
  }                                                                                        \
  auto build(raft::resources const& res,                                                   \
             const bitplane_index_params& params,                                          \
             raft::host_matrix_view<const T, int64_t, raft::row_major> dataset)            \
    -> bitplane_index<T, int64_t>                                                          \
  {                                                                                        \
    return detail::bitplane::build<T>(                                                     \
      res, params, dataset.data_handle(), dataset.extent(0), dataset.extent(1), true);     \
  }                                                                                        \
  void serialize(raft::resources const& res,                                               \
                 const std::string& filename,                                              \
                 const bitplane_index<T, int64_t>& index)                                  \
  {                                                                                        \
    detail::bitplane::serialize<T>(res, filename, index);                                  \
  }                                                                                        \
  void serialize(                                                                          \
    raft::resources const& res, std::ostream& os, const bitplane_index<T, int64_t>& index) \
  {                                                                                        \
    detail::bitplane::serialize<T>(res, os, index);                                        \
  }                                                                                        \
  void deserialize(raft::resources const& res,                                             \
                   const std::string& filename,                                            \
                   bitplane_index<T, int64_t>* index,                                      \
                   std::optional<uint32_t> device_levels,                                  \
                   std::optional<memory_placement> id_map,                                 \
                   const std::optional<level_file>& levels)                                \
  {                                                                                        \
    using detail::bitplane::deserialize_impl;                                              \
    cuvs::util::kvikio_file_reader reader(filename);                                       \
    *index = deserialize_impl<T>(res, reader, device_levels, id_map, levels);              \
  }                                                                                        \
  void deserialize(raft::resources const& res,                                             \
                   std::istream& is,                                                       \
                   bitplane_index<T, int64_t>* index,                                      \
                   std::optional<uint32_t> device_levels,                                  \
                   std::optional<memory_placement> id_map,                                 \
                   const std::optional<level_file>& levels)                                \
  {                                                                                        \
    using detail::bitplane::deserialize_impl;                                              \
    *index = deserialize_impl<T>(res, is, device_levels, id_map, levels);                  \
  }                                                                                        \
  void reorder_rows(raft::resources const& res,                                            \
                    const bitplane_index<T, int64_t>& index,                               \
                    const row_file& in,                                                    \
                    const std::string& out_path,                                           \
                    uint64_t buffer_bytes)                                                 \
  {                                                                                        \
    detail::bitplane::reorder_rows<T>(res, index, in, out_path, buffer_bytes);             \
  }                                                                                        \
  void row_positions(raft::resources const& res,                                           \
                     const bitplane_index<T, int64_t>& index,                              \
                     raft::device_vector_view<const int64_t, int64_t> ids,                 \
                     raft::device_vector_view<int64_t, int64_t> positions)                 \
  {                                                                                        \
    RAFT_EXPECTS(positions.extent(0) == ids.extent(0),                                     \
                 "ivf_rabitq row_positions: positions must have one entry per id");        \
    detail::bitplane::row_positions<T>(                                                    \
      res, index, ids.data_handle(), ids.extent(0), positions.data_handle());              \
  }

CUVS_INST_IVF_RABITQ_BITPLANE_BUILD(float)
CUVS_INST_IVF_RABITQ_BITPLANE_BUILD(half)
#undef CUVS_INST_IVF_RABITQ_BITPLANE_BUILD

void reorder_rows(raft::resources const& res,
                  const std::string& index_path,
                  const row_file& in,
                  const std::string& out_path,
                  uint64_t buffer_bytes)
{
  std::ifstream is(index_path, std::ios::binary);
  RAFT_EXPECTS(is.good(), "ivf_rabitq reorder_rows: cannot open %s", index_path.c_str());
  // the output must not replace the index file either (checked before anything is written)
  const auto index_id = detail::bitplane::identity_of_path(index_path);
  RAFT_EXPECTS(index_id.has_value(),
               "ivf_rabitq reorder_rows: cannot stat %s: %s",
               index_path.c_str(),
               std::strerror(errno));
  detail::bitplane::refuse_output_over_input(
    *index_id, "the index file " + index_path, out_path, "ivf_rabitq reorder_rows");
  const auto r = detail::bitplane::read_serialized_row_order(res, is);
  if (cuvs::util::validate_serialized_dtype<float>(r.dtype, sizeof(r.dtype))) {
    detail::bitplane::reorder_rows<float>(
      res, r.n_rows, r.dim, r.fingerprint, r.ids.data(), in, out_path, buffer_bytes);
  } else if (cuvs::util::validate_serialized_dtype<half>(r.dtype, sizeof(r.dtype))) {
    detail::bitplane::reorder_rows<half>(
      res, r.n_rows, r.dim, r.fingerprint, r.ids.data(), in, out_path, buffer_bytes);
  } else {
    RAFT_FAIL("ivf_rabitq reorder_rows: %s holds neither float nor half rows", index_path.c_str());
  }
}

void write_level_file(raft::resources const& res,
                      const bitplane_index<float, int64_t>& index,
                      const std::string& path)
{
  detail::bitplane::write_level_file<float>(res, index, path);
}
void write_level_file(raft::resources const& res,
                      const bitplane_index<half, int64_t>& index,
                      const std::string& path)
{
  detail::bitplane::write_level_file<half>(res, index, path);
}

namespace helpers::bitplane_codepacker {

namespace {
auto packed_bytes(int64_t n_rows, int64_t padded_dim, const std::vector<uint32_t>& level_bits)
  -> int64_t
{
  int64_t total = 0;
  for (auto b : level_bits) {
    total += n_rows * padded_dim * b / 8;
  }
  return total;
}
}  // namespace

void pack(raft::resources const& res,
          raft::device_matrix_view<const uint8_t, int64_t, raft::row_major> codes,
          const std::vector<uint32_t>& level_bits,
          raft::device_vector_view<uint8_t, int64_t> levels)
{
  const auto layout = detail::bitplane::make_level_layout(level_bits);
  RAFT_EXPECTS(codes.extent(1) % 32 == 0,
               "bitplane_codepacker::pack: padded_dim must be a multiple of 32");
  RAFT_EXPECTS(reinterpret_cast<uintptr_t>(codes.data_handle()) % 4 == 0 &&
                 reinterpret_cast<uintptr_t>(levels.data_handle()) % 4 == 0,
               "bitplane_codepacker::pack: codes and levels must be 4-byte aligned");
  RAFT_EXPECTS(levels.extent(0) == packed_bytes(codes.extent(0), codes.extent(1), level_bits),
               "bitplane_codepacker::pack: levels must hold n_rows * padded_dim * "
               "sum(level_bits) / 8 bytes");
  const auto n  = codes.extent(0);
  const auto pd = static_cast<uint32_t>(codes.extent(1));
  detail::bitplane::pack_levels(
    res,
    codes.data_handle(),
    n,
    pd,
    layout,
    nullptr,
    detail::bitplane::concatenated_levels(levels.data_handle(), n, pd, layout));
}

void unpack(raft::resources const& res,
            raft::device_vector_view<const uint8_t, int64_t> levels,
            const std::vector<uint32_t>& level_bits,
            uint32_t n_levels,
            raft::device_matrix_view<uint8_t, int64_t, raft::row_major> codes)
{
  const auto layout = detail::bitplane::make_level_layout(level_bits);
  RAFT_EXPECTS(n_levels >= 1 && n_levels <= level_bits.size(),
               "bitplane_codepacker::unpack: n_levels must be in [1, level_bits.size()]");
  RAFT_EXPECTS(codes.extent(1) % 32 == 0,
               "bitplane_codepacker::unpack: padded_dim must be a multiple of 32");
  RAFT_EXPECTS(reinterpret_cast<uintptr_t>(codes.data_handle()) % 4 == 0 &&
                 reinterpret_cast<uintptr_t>(levels.data_handle()) % 4 == 0,
               "bitplane_codepacker::unpack: codes and levels must be 4-byte aligned");
  RAFT_EXPECTS(levels.extent(0) == packed_bytes(codes.extent(0), codes.extent(1), level_bits),
               "bitplane_codepacker::unpack: levels must hold n_rows * padded_dim * "
               "sum(level_bits) / 8 bytes");
  const auto n  = codes.extent(0);
  const auto pd = static_cast<uint32_t>(codes.extent(1));
  detail::bitplane::unpack_levels(
    res,
    detail::bitplane::concatenated_levels(levels.data_handle(), n, pd, layout),
    n,
    pd,
    layout,
    static_cast<int>(n_levels),
    codes.data_handle());
}

}  // namespace helpers::bitplane_codepacker

auto bitplane_memory(int64_t n_rows,
                     uint32_t dim,
                     const bitplane_index_params& params,
                     size_t row_size,
                     std::optional<uint32_t> host_levels) -> bitplane_memory_estimate
{
  const auto level_bits =
    detail::bitplane::resolve_level_bits(params.bits_per_dim, params.level_bits);
  // the shape checks of the index constructor, and the build's row limit
  const uint64_t n = static_cast<uint64_t>(detail::bitplane::checked_n_rows(n_rows));
  RAFT_EXPECTS(n_rows <= detail::bitplane::kMaxIndexRows,
               "ivf_rabitq bit-plane index: at most 2^31 - 1 rows are supported");
  const uint64_t pd = detail::bitplane::checked_padded_dim(dim);
  const auto L      = static_cast<uint32_t>(level_bits.size());
  const uint32_t device_levels =
    params.device_levels == 0 ? L : std::min<uint32_t>(params.device_levels, L);
  // the refine levels after device_levels in pinned host memory; the others on a level file
  const uint32_t host = host_levels.value_or(L - device_levels);
  RAFT_EXPECTS(host <= L - device_levels,
               "bitplane_memory: host_levels (%u) is more than the %u refine levels after "
               "device_levels",
               host,
               L - device_levels);
  bitplane_memory_estimate est;
  for (size_t k = 0; k < level_bits.size(); k++) {
    bitplane_memory_estimate::level l;
    l.bits         = level_bits[k];
    l.code_bytes   = n * pd * level_bits[k] / 8;
    l.factor_bytes = n * ((k == 0 && params.level0_factors == factor_dtype::float16) ? 8 : 16);
    l.record_bytes = static_cast<uint32_t>(pd * level_bits[k] / 8);
    if (k > 0) {
      const auto stride =
        detail::bitplane::record_bytes(static_cast<uint32_t>(pd),
                                       level_bits[k],
                                       detail::bitplane::record_alignment(params.refine_records));
      l.record_bytes = stride;
      l.padding_bytes =
        static_cast<uint64_t>(detail::bitplane::record_level_bytes(n_rows, stride)) - l.code_bytes -
        l.factor_bytes;
    }
    l.placement          = k < device_levels          ? level_placement::device
                           : k < device_levels + host ? level_placement::host
                                                      : level_placement::file;
    const uint64_t array = l.code_bytes + l.factor_bytes + l.padding_bytes;
    (l.placement == level_placement::device ? est.device_bytes
     : l.placement == level_placement::host ? est.host_bytes
                                            : est.file_bytes) += array;
    est.levels.push_back(l);
  }
  const uint64_t nl = params.n_lists;
  // ids, lists (offsets, sizes, residual norms), centroids (plain and rotated, norms), rotation
  (params.id_map == memory_placement::host ? est.host_bytes : est.device_bytes) +=
    n * sizeof(detail::bitplane::id_map_t);
  est.device_bytes += nl * (8 + 4 + 4) + 8 + nl * (dim + pd + 1) * 4 +
                      (params.rotation == rotation_kind::haar ? pd * pd * 4 : pd);
  if (params.level0_factors == factor_dtype::float16) { est.device_bytes += nl * 16; }
  est.row_bytes = n * dim * row_size;
  return est;
}
}  // namespace cuvs::neighbors::ivf_rabitq
