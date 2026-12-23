/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "../core/interop.hpp"

#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/common.h>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/range_search.h>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/device_csr_matrix.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>

#include <dlpack/dlpack.h>

#include <cstdint>
#include <optional>

/** The owning result of a range search (empty until a search fills it). */
struct cuvsRangeResult {
  std::optional<raft::device_csr_matrix<float, int64_t, int64_t, int64_t>> csr;
};

/** A probe-margin calibration. */
struct cuvsRangeCalibration {
  cuvs::neighbors::range_calibration calibration;
};

/** Argument conversions shared by the range-search C APIs of the indexes. */
namespace cuvs::neighbors::range_c {

/** The radius argument: a float32 device tensor [n_queries] or [1], or a host tensor [1]. */
struct radii_arg {
  std::optional<raft::device_vector_view<const float, int64_t>> device;
  float host = 0;
};

inline auto parse_radii(DLManagedTensor* tensor, int64_t n_queries) -> radii_arg
{
  RAFT_EXPECTS(tensor != nullptr, "radii must not be NULL");
  const auto& t = tensor->dl_tensor;
  RAFT_EXPECTS(t.ndim == 1 && t.dtype.code == kDLFloat && t.dtype.bits == 32,
               "radii must be a float32 vector");
  RAFT_EXPECTS(t.shape[0] == 1 || t.shape[0] == n_queries,
               "radii must hold one radius per query, or a single radius");
  radii_arg out;
  if (t.device.device_type == kDLCPU) {
    RAFT_EXPECTS(t.shape[0] == 1, "radii in host memory must be a single radius");
    out.host = *reinterpret_cast<const float*>(static_cast<const char*>(t.data) + t.byte_offset);
  } else {
    out.device =
      cuvs::core::from_dlpack<raft::device_vector_view<const float, int64_t>>(tensor);
  }
  return out;
}

/** An optional device vector argument (NULL: none). */
template <typename T>
auto optional_vector(DLManagedTensor* tensor)
  -> std::optional<raft::device_vector_view<T, int64_t>>
{
  if (tensor == nullptr) { return std::nullopt; }
  RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(tensor->dl_tensor),
               "optional range-search arguments must be in device memory");
  return cuvs::core::from_dlpack<raft::device_vector_view<T, int64_t>>(tensor);
}

/** A required device vector argument. */
template <typename T>
auto device_vector(DLManagedTensor* tensor, const char* name)
  -> raft::device_vector_view<T, int64_t>
{
  RAFT_EXPECTS(tensor != nullptr, "%s must not be NULL", name);
  RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(tensor->dl_tensor),
               "%s must be in device memory",
               name);
  return cuvs::core::from_dlpack<raft::device_vector_view<T, int64_t>>(tensor);
}

static_assert(static_cast<int>(cuvs::neighbors::range_status::complete) == CUVS_RANGE_COMPLETE &&
                static_cast<int>(cuvs::neighbors::range_status::overflow) == CUVS_RANGE_OVERFLOW &&
                static_cast<int>(cuvs::neighbors::range_status::incomplete) ==
                  CUVS_RANGE_INCOMPLETE &&
                static_cast<int>(cuvs::neighbors::range_status::truncated) == CUVS_RANGE_TRUNCATED,
              "cuvsRangeStatus must match cuvs::neighbors::range_status");

static_assert(static_cast<int>(cuvs::neighbors::range_select::any) == CUVS_RANGE_SELECT_ANY &&
                static_cast<int>(cuvs::neighbors::range_select::best) == CUVS_RANGE_SELECT_BEST,
              "cuvsRangeSelect must match cuvs::neighbors::range_select");

/** The `select` of the C range search parameters as range_select. */
inline auto range_select(cuvsRangeSelect select) -> cuvs::neighbors::range_select
{
  RAFT_EXPECTS(select == CUVS_RANGE_SELECT_ANY || select == CUVS_RANGE_SELECT_BEST,
               "Unknown range select %d (CUVS_RANGE_SELECT_ANY or CUVS_RANGE_SELECT_BEST)",
               static_cast<int>(select));
  return static_cast<cuvs::neighbors::range_select>(select);
}

/** The optional per-query status output (a uint8 tensor) as range_status. */
inline auto optional_status(DLManagedTensor* tensor)
  -> std::optional<raft::device_vector_view<cuvs::neighbors::range_status, int64_t>>
{
  auto v = optional_vector<uint8_t>(tensor);
  if (!v.has_value()) { return std::nullopt; }
  return raft::make_device_vector_view<cuvs::neighbors::range_status, int64_t>(
    reinterpret_cast<cuvs::neighbors::range_status*>(v->data_handle()), v->extent(0));
}

/**
 * The optional `total_neighbors` output (an int64 device tensor [n_queries]) as the view of the
 * search parameters (empty: none).
 */
inline auto optional_totals(DLManagedTensor* tensor, int64_t n_queries)
  -> raft::device_vector_view<int64_t, int64_t>
{
  auto v = optional_vector<int64_t>(tensor);
  if (!v.has_value()) { return {}; }
  RAFT_EXPECTS(v->extent(0) == n_queries,
               "total_neighbors must hold one count per query (%ld), not %ld",
               static_cast<long>(n_queries),
               static_cast<long>(v->extent(0)));
  return *v;
}

/**
 * The optional per-query status output of the owning form (a uint8 device tensor [n_queries]) as
 * the view of the search parameters (empty: none).
 */
inline auto optional_query_status(DLManagedTensor* tensor, int64_t n_queries)
  -> raft::device_vector_view<cuvs::neighbors::range_status, int64_t>
{
  auto v = optional_status(tensor);
  if (!v.has_value()) { return {}; }
  RAFT_EXPECTS(v->extent(0) == n_queries,
               "status must hold one status per query (%ld), not %ld",
               static_cast<long>(n_queries),
               static_cast<long>(v->extent(0)));
  return *v;
}

/** The 1-element int64 device tensor of `n_neighbors` as a scalar view. */
inline auto n_neighbors_arg(DLManagedTensor* tensor) -> raft::device_scalar_view<int64_t>
{
  auto v = device_vector<int64_t>(tensor, "n_neighbors");
  RAFT_EXPECTS(v.extent(0) == 1, "n_neighbors must be a 1-element int64 tensor");
  return raft::make_device_scalar_view<int64_t>(v.data_handle());
}

/**
 * Calls `fn(filter)` with the C++ sample filter of a cuvsFilter (no filter, or a bitset over
 * `n_rows` dataset indices).
 */
template <typename Fn>
void with_filter(cuvsFilter filter, int64_t n_rows, Fn&& fn)
{
  if (filter.type == NO_FILTER) {
    fn(cuvs::neighbors::filtering::none_sample_filter{});
  } else if (filter.type == BITSET) {
    using filter_mdspan_type = raft::device_vector_view<std::uint32_t, int64_t, raft::row_major>;
    RAFT_EXPECTS(filter.addr != 0, "A BITSET filter needs a bitset tensor (filter.addr is NULL)");
    auto tensor = reinterpret_cast<DLManagedTensor*>(filter.addr);
    RAFT_EXPECTS(cuvs::core::is_dlpack_device_compatible(tensor->dl_tensor),
                 "The filter's bitset must be in device memory");
    auto removed = cuvs::core::from_dlpack<filter_mdspan_type>(tensor);
    RAFT_EXPECTS(removed.extent(0) >= (n_rows + 31) / 32,
                 "The filter's bitset holds %ld words, fewer than the %ld its %ld rows need",
                 static_cast<long>(removed.extent(0)),
                 static_cast<long>((n_rows + 31) / 32),
                 static_cast<long>(n_rows));
    cuvs::core::bitset_view<std::uint32_t, int64_t> bitset(removed, n_rows);
    fn(cuvs::neighbors::filtering::bitset_filter(bitset));
  } else {
    RAFT_FAIL("Unsupported filter type for range search: BITMAP");
  }
}

/** The calibration params of the C API as C++ params. */
inline auto calibration_params(const cuvsRangeCalibrationParams& p)
  -> cuvs::neighbors::range_calibration_params
{
  RAFT_EXPECTS(p.n_radii == 0 || p.radii != nullptr, "radii must not be NULL");
  RAFT_EXPECTS(p.rule == CUVS_RANGE_PROBE_RULE_GAP || p.rule == CUVS_RANGE_PROBE_RULE_CAP ||
                 p.rule == CUVS_RANGE_PROBE_RULE_AUTO,
               "Unknown probe rule %d",
               static_cast<int>(p.rule));
  cuvs::neighbors::range_calibration_params out;
  out.radii.assign(p.radii, p.radii + p.n_radii);
  out.coverage             = p.coverage;
  out.alpha                = p.alpha;
  out.list_spread_quantile = p.list_spread_quantile;
  if (p.rule != CUVS_RANGE_PROBE_RULE_AUTO) {
    out.rule = static_cast<cuvs::neighbors::range_probe_rule>(p.rule);
  }
  return out;
}

}  // namespace cuvs::neighbors::range_c
