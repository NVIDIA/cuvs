/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "detail/range/calibration.cuh"
#include "detail/range/range_common.cuh"

#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/serialize.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>

namespace cuvs::neighbors {

namespace {

/** Leading bytes of a serialized calibration. */
constexpr char kCalibrationMagic[8] = {'c', 'v', 's', 'r', 'c', 'a', 'l', '\0'};
/** Version of the calibration format. */
constexpr int32_t kCalibrationVersion = 1;

template <typename T>
void write_vector(raft::resources const& res, std::ostream& os, const std::vector<T>& v)
{
  raft::serialize_scalar(res, os, static_cast<int64_t>(v.size()));
  auto view =
    raft::make_host_vector_view<const T, int64_t>(v.data(), static_cast<int64_t>(v.size()));
  raft::serialize_mdspan(res, os, view);
}

template <typename T>
void read_vector(raft::resources const& res, std::istream& is, std::vector<T>& v)
{
  const auto n = raft::deserialize_scalar<int64_t>(res, is);
  RAFT_EXPECTS(n >= 0 && n <= detail::range::kMaxCalibrationPoints,
               "Corrupt range calibration: %ld points",
               static_cast<long>(n));
  v.resize(n);
  auto view = raft::make_host_vector_view<T, int64_t>(v.data(), n);
  raft::deserialize_mdspan(res, is, view);
}

}  // namespace

auto make_uniform_range_calibration(cuvs::distance::DistanceType metric, float margin)
  -> range_calibration
{
  detail::range::check_range_metric(metric);
  RAFT_EXPECTS(!std::isnan(margin), "The probe margin must not be NaN");
  // One point at each end of the float range covers every finite radius.
  range_calibration cal;
  cal.metric    = metric;
  cal.radii     = {std::numeric_limits<float>::lowest(), std::numeric_limits<float>::max()};
  cal.margins   = {margin, margin};
  cal.coverage  = 0;
  cal.alpha     = 0;
  cal.n_queries = {0, 0};  // n_lists = dim = centroid_checksum = 0: valid for any index
  if (detail::range::is_similarity(metric)) {
    std::swap(cal.radii[0], cal.radii[1]);  // from the most to the least selective
  }
  return cal;
}

void compute_probe_margins(raft::resources const& res,
                           const range_calibration& calibration,
                           raft::device_vector_view<const float, int64_t> radii,
                           raft::device_vector_view<float, int64_t> margins)
{
  RAFT_EXPECTS(calibration.rule == range_probe_rule::gap,
               "The margins of a cap-rule calibration go with its list spreads: use the "
               "compute_probe_margins overload that also writes them");
  detail::range::margins_from_calibration(res, calibration, radii, margins);
}

void compute_probe_margins(raft::resources const& res,
                           const range_calibration& calibration,
                           raft::device_vector_view<const float, int64_t> radii,
                           raft::device_vector_view<float, int64_t> margins,
                           raft::device_vector_view<float, int64_t> list_spreads)
{
  RAFT_EXPECTS(list_spreads.extent(0) == static_cast<int64_t>(calibration.list_spreads.size()),
               "list_spreads must hold the calibration's %zu list spreads",
               calibration.list_spreads.size());
  detail::range::margins_from_calibration(res, calibration, radii, margins);
  if (!calibration.list_spreads.empty()) {
    raft::copy(list_spreads.data_handle(),
               calibration.list_spreads.data(),
               calibration.list_spreads.size(),
               raft::resource::get_cuda_stream(res));
  }
}

void serialize_range_calibration(raft::resources const& res,
                                 std::ostream& os,
                                 const range_calibration& calibration)
{
  // the same checks as on reading, so that every written calibration can be read back
  detail::range::validate_range_calibration(calibration);
  os.write(kCalibrationMagic, sizeof(kCalibrationMagic));
  raft::serialize_scalar(res, os, kCalibrationVersion);
  raft::serialize_scalar(res, os, static_cast<int32_t>(calibration.metric));
  raft::serialize_scalar(res, os, calibration.n_lists);
  raft::serialize_scalar(res, os, calibration.dim);
  raft::serialize_scalar(res, os, calibration.centroid_checksum);
  raft::serialize_scalar(res, os, calibration.coverage);
  raft::serialize_scalar(res, os, calibration.alpha);
  write_vector(res, os, calibration.radii);
  write_vector(res, os, calibration.margins);
  write_vector(res, os, calibration.n_queries);
  raft::serialize_scalar(res, os, static_cast<int32_t>(calibration.rule));
  raft::serialize_scalar(res, os, static_cast<int64_t>(calibration.list_spreads.size()));
  if (!calibration.list_spreads.empty()) {
    raft::serialize_mdspan(
      res,
      os,
      raft::make_host_vector_view<const float, int64_t>(
        calibration.list_spreads.data(), static_cast<int64_t>(calibration.list_spreads.size())));
  }
  RAFT_EXPECTS(static_cast<bool>(os), "Failed to write the range calibration");
}

void deserialize_range_calibration(raft::resources const& res,
                                   std::istream& is,
                                   range_calibration* calibration)
{
  RAFT_EXPECTS(calibration != nullptr, "calibration must not be null");
  char magic[sizeof(kCalibrationMagic)];
  is.read(magic, sizeof(magic));
  RAFT_EXPECTS(static_cast<bool>(is) && std::memcmp(magic, kCalibrationMagic, sizeof(magic)) == 0,
               "Not a range calibration");
  const auto version = raft::deserialize_scalar<int32_t>(res, is);
  RAFT_EXPECTS(version == kCalibrationVersion,
               "Unsupported range calibration version %d (expected %d)",
               version,
               kCalibrationVersion);
  range_calibration cal;
  cal.metric =
    static_cast<cuvs::distance::DistanceType>(raft::deserialize_scalar<int32_t>(res, is));
  cal.n_lists           = raft::deserialize_scalar<uint32_t>(res, is);
  cal.dim               = raft::deserialize_scalar<uint32_t>(res, is);
  cal.centroid_checksum = raft::deserialize_scalar<uint64_t>(res, is);
  cal.coverage          = raft::deserialize_scalar<double>(res, is);
  cal.alpha             = raft::deserialize_scalar<double>(res, is);
  read_vector(res, is, cal.radii);
  read_vector(res, is, cal.margins);
  read_vector(res, is, cal.n_queries);
  const auto rule = raft::deserialize_scalar<int32_t>(res, is);
  RAFT_EXPECTS(rule == static_cast<int32_t>(range_probe_rule::gap) ||
                 rule == static_cast<int32_t>(range_probe_rule::cap),
               "Corrupt range calibration: probe rule %d",
               rule);
  cal.rule     = static_cast<range_probe_rule>(rule);
  const auto n = raft::deserialize_scalar<int64_t>(res, is);
  RAFT_EXPECTS(n >= 0 && n == (cal.rule == range_probe_rule::cap ? int64_t(cal.n_lists) : 0),
               "Corrupt range calibration: %ld list spreads for %u lists",
               static_cast<long>(n),
               cal.n_lists);
  cal.list_spreads.resize(n);
  if (n > 0) {
    raft::deserialize_mdspan(
      res, is, raft::make_host_vector_view<float, int64_t>(cal.list_spreads.data(), n));
  }
  RAFT_EXPECTS(static_cast<bool>(is), "Truncated range calibration");
  detail::range::validate_range_calibration(cal);
  *calibration = std::move(cal);
}

}  // namespace cuvs::neighbors
