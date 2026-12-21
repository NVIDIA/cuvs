/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../../../util/kvikio_serialize.hpp"
#include "../../../util/serialize_validation.hpp"
#include "common.cuh"
#include "row_file.hpp"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>
#include <cuvs/preprocessing/quantize/rabitq.hpp>
#include <cuvs/util/file_io.hpp>
#include <cuvs/util/numpy_dtype.hpp>

#include <raft/core/copy.hpp>
#include <raft/core/detail/macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/serialize.hpp>

#include <rmm/device_uvector.hpp>

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/*
 * Layout: a 4-byte numpy dtype prefix of the row type (as IVF-Flat), a format tag, the version,
 * the scalars (the metric, the shape and level schedule with the level-0 factor type, the record
 * layout and the rotation kind, the number of levels in device memory, the rotation error, the
 * placement of the id map (uint8, 0: device memory) and the row fingerprint (a uint32 count of at
 * most kFingerprintRows + 2 samples, then each sample's int64 id, int64 position and uint64 hash)),
 * the encoder, the rotation (Haar matrix, or the fht_kac sign bits), then the arrays as numpy
 * blobs: the centroids and lists (see kSerializedArraysBeforeIdMap), the id map, level 0's codes
 * and its fp32 factors, the records of every later level (one uint8 blob per level, byte for byte
 * the level's array: whole 4 KiB blocks of records), and the fp16 level-0 factors with their
 * scales. The attached rows are not part of the index and are never written.
 */
constexpr int kSerializationVersion = 2;
constexpr uint32_t kFormatTag       = 0x62727062u;  // "bprb": bit-plane RaBitQ

/** Every position's dataset index is in range (one flag for the whole array). */
RAFT_KERNEL check_indices_kernel(const int64_t* __restrict__ ids, int64_t n, int* __restrict__ bad)
{
  for (int64_t i = blockIdx.x * int64_t{blockDim.x} + threadIdx.x; i < n;
       i += int64_t{gridDim.x} * blockDim.x) {
    if (ids[i] < 0 || ids[i] >= n) { *bad = 1; }
  }
}

template <typename T, typename Output>
void serialize(raft::resources const& res, Output& os, const bitplane_index<T, int64_t>& index)
{
  std::string dtype_string = cuvs::util::detail::numpy_dtype_string<T>();
  dtype_string.resize(4);
  os << dtype_string;
  raft::serialize_scalar(res, os, kFormatTag);
  raft::serialize_scalar(res, os, kSerializationVersion);
  raft::serialize_scalar(res, os, index.metric());
  raft::serialize_scalar(res, os, static_cast<int64_t>(index.size()));
  raft::serialize_scalar(res, os, index.dim());
  raft::serialize_scalar(res, os, index.n_lists());
  raft::serialize_scalar(res, os, index.n_levels());
  for (const auto b : index.level_bits()) {
    raft::serialize_scalar(res, os, static_cast<uint8_t>(b));
  }
  raft::serialize_scalar(res, os, static_cast<uint8_t>(index.level0_factor_dtype()));
  raft::serialize_scalar(res, os, static_cast<uint8_t>(index.refine_record_layout()));
  raft::serialize_scalar(res, os, static_cast<uint8_t>(index.rotation()));
  raft::serialize_scalar(res, os, index.device_levels());
  raft::serialize_scalar(res, os, index.rotation_error());
  // the id map's placement and the dataset fingerprint (not the rows, nor any path)
  raft::serialize_scalar(res, os, static_cast<uint8_t>(index.id_map_placement()));
  raft::serialize_scalar(res, os, static_cast<uint32_t>(index.row_fingerprint().size()));
  for (const row_sample& r : index.row_fingerprint()) {
    raft::serialize_scalar(res, os, r.id);
    raft::serialize_scalar(res, os, r.position);
    raft::serialize_scalar(res, os, r.hash);
  }

  const auto& e = index.encoder();
  raft::serialize_scalar(res, os, e.params_quantizer.ex_bits);
  raft::serialize_scalar(res, os, e.params_quantizer.seed);
  raft::serialize_scalar(res, os, static_cast<uint8_t>(e.params_quantizer.delta_mode));
  raft::serialize_scalar(res, os, e.params_quantizer.use_fast);
  raft::serialize_scalar(res, os, e.params_quantizer.coarse_samples);
  raft::serialize_scalar(res, os, e.params_quantizer.fine_samples);
  raft::serialize_scalar(res, os, e.const_scaling_factor);
  raft::serialize_scalar(res, os, e.dim);
  raft::serialize_scalar(res, os, e.padded_dim);
  if (index.rotation() == rotation_kind::haar) {
    cuvs::util::detail::serialize_mdspan(res, os, index.rotation_matrix());
  } else {
    cuvs::util::detail::serialize_mdspan(
      res, os, raft::make_const_mdspan(index.fht_rotator().flip_bits.view()));
  }

  const int64_t n = index.size();
  cuvs::util::detail::serialize_mdspan(res, os, index.centers());
  cuvs::util::detail::serialize_mdspan(res, os, index.center_norms());
  cuvs::util::detail::serialize_mdspan(res, os, index.rotated_centers());
  cuvs::util::detail::serialize_mdspan(res, os, index.list_offsets());
  cuvs::util::detail::serialize_mdspan(res, os, index.list_sizes());
  cuvs::util::detail::serialize_mdspan(res, os, index.max_residual_norms());
  cuvs::util::detail::serialize_mdspan(res, os, index.indices());
  cuvs::util::detail::serialize_mdspan(res,
                                       os,
                                       raft::make_device_matrix_view<const uint8_t, int64_t>(
                                         index.level_data(0), n, index.level_row_bytes(0)));
  if (index.level0_factor_data() != nullptr) {
    cuvs::util::detail::serialize_mdspan(
      res,
      os,
      raft::make_device_matrix_view<const float, int64_t>(index.level0_factor_data(), n, 4));
  }
  for (uint32_t k = 1; k < index.n_levels(); k++) {
    cuvs::util::detail::serialize_mdspan(res,
                                         os,
                                         raft::make_device_vector_view<const uint8_t, int64_t>(
                                           index.level_data(k), index.level_bytes(k)));
  }
  if (index.level0_factor_dtype() == factor_dtype::float16) {
    cuvs::util::detail::serialize_mdspan(res, os, index.level0_factors_half());
    cuvs::util::detail::serialize_mdspan(res, os, index.level0_factor_scales());
  }
  raft::resource::sync_stream(res);
}

template <typename T>
void serialize(raft::resources const& res,
               const std::string& filename,
               const bitplane_index<T, int64_t>& index)
{
  cuvs::util::kvikio_ofstream of(filename);
  serialize(res, of, index);
  of.close();
  if (!of) { RAFT_FAIL("Error writing output %s", filename.c_str()); }
}

template <typename T, typename Input>
auto deserialize_impl(raft::resources const& res,
                      Input& input,
                      std::optional<uint32_t> device_levels_override,
                      std::optional<memory_placement> id_map_override) -> bitplane_index<T, int64_t>
{
  auto& is = cuvs::util::detail::input_stream(input);
  char dtype_string[4];
  RAFT_EXPECTS(is.read(dtype_string, 4), "ivf_rabitq::deserialize: failed to read dtype prefix");
  RAFT_EXPECTS(cuvs::util::validate_serialized_dtype<T>(dtype_string, sizeof(dtype_string)),
               "ivf_rabitq::deserialize: serialized dtype prefix does not match requested type");
  RAFT_EXPECTS(raft::deserialize_scalar<uint32_t>(res, is) == kFormatTag,
               "ivf_rabitq::deserialize: not an IVF-RaBitQ bit-plane index");
  const auto ver = raft::deserialize_scalar<int>(res, is);
  RAFT_EXPECTS(ver == kSerializationVersion,
               "ivf_rabitq::deserialize: serialization version mismatch, expected %d, got %d",
               kSerializationVersion,
               ver);
  const auto metric   = raft::deserialize_scalar<cuvs::distance::DistanceType>(res, is);
  const auto n_rows   = raft::deserialize_scalar<int64_t>(res, is);
  const auto dim      = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_lists  = raft::deserialize_scalar<uint32_t>(res, is);
  const auto n_levels = raft::deserialize_scalar<uint32_t>(res, is);
  RAFT_EXPECTS(n_levels >= 1 && n_levels <= kMaxLevels, "ivf_rabitq::deserialize: invalid levels");
  RAFT_EXPECTS(dim <= kMaxDim,
               "ivf_rabitq::deserialize: invalid dim %u (at most %u dimensions)",
               dim,
               kMaxDim);
  std::vector<uint32_t> level_bits(n_levels);
  uint32_t bits = 0;
  for (auto& b : level_bits) {
    b = raft::deserialize_scalar<uint8_t>(res, is);
    bits += b;
  }
  const auto f0       = static_cast<factor_dtype>(raft::deserialize_scalar<uint8_t>(res, is));
  const auto records  = static_cast<record_layout>(raft::deserialize_scalar<uint8_t>(res, is));
  const auto rotation = static_cast<rotation_kind>(raft::deserialize_scalar<uint8_t>(res, is));
  auto device_levels  = raft::deserialize_scalar<uint32_t>(res, is);
  const auto rot_err  = raft::deserialize_scalar<float>(res, is);
  RAFT_EXPECTS(cuvs::util::is_valid_distance_type(metric),
               "ivf_rabitq::deserialize: invalid metric value %d",
               static_cast<int>(metric));
  check_metric(metric);
  auto id_map          = static_cast<memory_placement>(raft::deserialize_scalar<uint8_t>(res, is));
  const auto n_samples = raft::deserialize_scalar<uint32_t>(res, is);
  RAFT_EXPECTS(id_map == memory_placement::device || id_map == memory_placement::host,
               "ivf_rabitq::deserialize: invalid id map placement");
  RAFT_EXPECTS(n_samples <= kFingerprintRows + 2,
               "ivf_rabitq::deserialize: invalid row fingerprint");
  std::vector<row_sample> fingerprint(n_samples);
  for (auto& r : fingerprint) {
    r.id       = raft::deserialize_scalar<int64_t>(res, is);
    r.position = raft::deserialize_scalar<int64_t>(res, is);
    r.hash     = raft::deserialize_scalar<uint64_t>(res, is);
  }
  RAFT_EXPECTS(n_rows > 0 && n_rows < (int64_t{1} << 31) && dim > 0 && n_lists > 0 &&
                 n_lists <= cuvs::util::kMaxIvfNLists &&
                 (rotation == rotation_kind::haar || rotation == rotation_kind::fht_kac) &&
                 (f0 == factor_dtype::float32 || f0 == factor_dtype::float16) &&
                 (records == record_layout::aligned || records == record_layout::packed) &&
                 device_levels >= 1 && device_levels <= n_levels && std::isfinite(rot_err) &&
                 rot_err >= 0,
               "ivf_rabitq::deserialize: invalid index header");
  for (const auto& r : fingerprint) {
    RAFT_EXPECTS(r.id >= 0 && r.id < n_rows && r.position >= 0 && r.position < n_rows,
                 "ivf_rabitq::deserialize: invalid row fingerprint");
  }
  (void)resolve_level_bits(bits, level_bits);

  preprocessing::quantize::rabitq::encoder e;
  e.params_quantizer.ex_bits = raft::deserialize_scalar<uint32_t>(res, is);
  e.params_quantizer.seed    = raft::deserialize_scalar<uint64_t>(res, is);
  const auto delta_mode      = raft::deserialize_scalar<uint8_t>(res, is);
  e.params_quantizer.delta_mode =
    static_cast<preprocessing::quantize::rabitq::delta_kind>(delta_mode);
  e.params_quantizer.use_fast       = raft::deserialize_scalar<bool>(res, is);
  e.params_quantizer.coarse_samples = raft::deserialize_scalar<uint32_t>(res, is);
  e.params_quantizer.fine_samples   = raft::deserialize_scalar<uint32_t>(res, is);
  e.const_scaling_factor            = raft::deserialize_scalar<float>(res, is);
  e.dim                             = raft::deserialize_scalar<int64_t>(res, is);
  e.padded_dim                      = raft::deserialize_scalar<int64_t>(res, is);
  const int64_t pd                  = raft::round_up_safe<int64_t>(dim, kChunkDim);
  RAFT_EXPECTS(delta_mode <= 2 && e.padded_dim == pd && e.dim == pd &&
                 e.params_quantizer.ex_bits + 1 == bits && std::isfinite(e.const_scaling_factor),
               "ivf_rabitq::deserialize: invalid encoder header");

  if (device_levels_override.has_value()) {
    RAFT_EXPECTS(*device_levels_override <= n_levels,
                 "ivf_rabitq::deserialize: device_levels must be at most the number of levels");
    device_levels = *device_levels_override == 0 ? n_levels : *device_levels_override;
  }
  if (id_map_override.has_value()) { id_map = *id_map_override; }
  bitplane_index<T, int64_t> index(
    res, metric, n_rows, dim, n_lists, level_bits, rotation, f0, device_levels, id_map, records);
  index.set_rotation_error(rot_err);
  index.set_encoder(e);
  index.set_row_fingerprint(std::move(fingerprint));
  if (rotation == rotation_kind::haar) {
    cuvs::util::detail::deserialize_mdspan(res, input, index.rotation_matrix());
  } else {
    auto& rot      = index.fht_rotator();
    rot.kind       = preprocessing::quantize::rabitq::rotator_kind::fht_kac;
    rot.padded_dim = pd;
    rot.flip_bits  = raft::make_device_vector<uint8_t, int64_t>(res, 4 * pd / 8);
    cuvs::util::detail::deserialize_mdspan(res, input, rot.flip_bits.view());
  }
  cuvs::util::detail::deserialize_mdspan(res, input, index.centers());
  cuvs::util::detail::deserialize_mdspan(res, input, index.center_norms());
  cuvs::util::detail::deserialize_mdspan(res, input, index.rotated_centers());
  cuvs::util::detail::deserialize_mdspan(res, input, index.list_offsets());
  cuvs::util::detail::deserialize_mdspan(res, input, index.list_sizes());
  cuvs::util::detail::deserialize_mdspan(res, input, index.max_residual_norms());
  cuvs::util::detail::deserialize_mdspan(res, input, index.indices());
  cuvs::util::detail::deserialize_mdspan(res,
                                         input,
                                         raft::make_device_matrix_view<uint8_t, int64_t>(
                                           index.level_data(0), n_rows, index.level_row_bytes(0)));
  if (index.level0_factor_data() != nullptr) {
    cuvs::util::detail::deserialize_mdspan(
      res,
      input,
      raft::make_device_matrix_view<float, int64_t>(index.level0_factor_data(), n_rows, 4));
  }
  for (uint32_t k = 1; k < index.n_levels(); k++) {
    cuvs::util::detail::deserialize_mdspan(
      res,
      input,
      raft::make_device_vector_view<uint8_t, int64_t>(index.level_data(k), index.level_bytes(k)));
  }
  if (f0 == factor_dtype::float16) {
    cuvs::util::detail::deserialize_mdspan(res, input, index.level0_factors_half());
    cuvs::util::detail::deserialize_mdspan(res, input, index.level0_factor_scales());
  }
  RAFT_EXPECTS(!is.fail(), "ivf_rabitq::deserialize: truncated or unreadable stream");
  // content checks: list offsets monotone and ending at n_rows, list sizes their differences,
  // indices in range, the centroid and residual norms (every bound depends on them) finite and
  // non-negative
  {
    auto stream = raft::resource::get_cuda_stream(res);
    std::vector<int64_t> offsets(int64_t{n_lists} + 1);
    std::vector<uint32_t> sizes(n_lists);
    std::vector<float> norms(2 * int64_t{n_lists});
    raft::copy(offsets.data(), index.list_offsets().data_handle(), offsets.size(), stream);
    raft::copy(sizes.data(), index.list_sizes().data_handle(), sizes.size(), stream);
    raft::copy(norms.data(), index.center_norms().data_handle(), n_lists, stream);
    raft::copy(norms.data() + n_lists, index.max_residual_norms().data_handle(), n_lists, stream);
    rmm::device_uvector<int> bad(1, stream);
    RAFT_CUDA_TRY(cudaMemsetAsync(bad.data(), 0, sizeof(int), stream.get()));
    check_indices_kernel<<<std::max<int64_t>(1, std::min<int64_t>((n_rows + 255) / 256, 4096)),
                           256,
                           0,
                           stream.get()>>>(index.indices().data_handle(), n_rows, bad.data());
    RAFT_CUDA_TRY(cudaPeekAtLastError());
    int h_bad = 0;
    raft::copy(&h_bad, bad.data(), 1, stream);
    raft::resource::sync_stream(res);
    bool ok = offsets[0] == 0 && offsets[n_lists] == n_rows && h_bad == 0;
    for (uint32_t l = 0; ok && l < n_lists; l++) {
      ok = offsets[l + 1] >= offsets[l] && offsets[l + 1] - offsets[l] == int64_t{sizes[l]};
    }
    RAFT_EXPECTS(ok, "ivf_rabitq::deserialize: inconsistent lists or indices");
    RAFT_EXPECTS(
      std::all_of(norms.begin(), norms.end(), [](float v) { return v >= 0 && std::isfinite(v); }),
      "ivf_rabitq::deserialize: invalid centroid or residual norms");
  }
  return index;
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
