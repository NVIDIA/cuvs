/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "range_search.hpp"

#include "../core/exceptions.hpp"
#include "../core/interop.hpp"

#include <cuvs/core/c_api.h>
#include <cuvs/neighbors/range_search.h>
#include <cuvs/neighbors/range_search.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resources.hpp>

#include <dlpack/dlpack.h>

#include <algorithm>
#include <cstdint>
#include <fstream>

namespace {

auto& csr_of(cuvsRangeResult_t result)
{
  RAFT_EXPECTS(result != nullptr, "result must not be NULL");
  RAFT_EXPECTS(result->csr.has_value(), "The range-search result has not been filled by a search");
  return *result->csr;
}

auto& calibration_of(cuvsRangeCalibration_t calibration)
{
  RAFT_EXPECTS(calibration != nullptr, "calibration must not be NULL");
  return calibration->calibration;
}

}  // namespace

extern "C" cuvsError_t cuvsRangeResultCreate(cuvsRangeResult_t* result)
{
  return cuvs::core::translate_exceptions([=] { *result = new cuvsRangeResult{}; });
}

extern "C" cuvsError_t cuvsRangeResultDestroy(cuvsRangeResult_t result)
{
  return cuvs::core::translate_exceptions([=] { delete result; });
}

extern "C" cuvsError_t cuvsRangeResultGetNQueries(cuvsRangeResult_t result, int64_t* n_queries)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(result != nullptr, "result must not be NULL");
    *n_queries = result->csr.has_value() ? result->csr->structure_view().get_n_rows() : 0;
  });
}

extern "C" cuvsError_t cuvsRangeResultGetNnz(cuvsRangeResult_t result, int64_t* nnz)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(result != nullptr, "result must not be NULL");
    *nnz = result->csr.has_value() ? result->csr->structure_view().get_nnz() : 0;
  });
}

extern "C" cuvsError_t cuvsRangeResultGetRowOffsets(cuvsRangeResult_t result,
                                                    DLManagedTensor* row_offsets)
{
  return cuvs::core::translate_exceptions([=] {
    auto st = csr_of(result).structure_view();
    cuvs::core::to_dlpack(
      raft::make_device_vector_view<int64_t, int64_t>(st.get_indptr().data(), st.get_n_rows() + 1),
      row_offsets);
  });
}

extern "C" cuvsError_t cuvsRangeResultGetIndices(cuvsRangeResult_t result,
                                                 DLManagedTensor* indices)
{
  return cuvs::core::translate_exceptions([=] {
    auto st = csr_of(result).structure_view();
    cuvs::core::to_dlpack(
      raft::make_device_vector_view<int64_t, int64_t>(st.get_indices().data(), st.get_nnz()),
      indices);
  });
}

extern "C" cuvsError_t cuvsRangeResultGetDistances(cuvsRangeResult_t result,
                                                   DLManagedTensor* distances)
{
  return cuvs::core::translate_exceptions([=] {
    auto& csr = csr_of(result);
    cuvs::core::to_dlpack(raft::make_device_vector_view<float, int64_t>(
                            csr.get_elements().data(), csr.structure_view().get_nnz()),
                          distances);
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationParamsCreate(cuvsRangeCalibrationParams_t* params)
{
  return cuvs::core::translate_exceptions([=] {
    const cuvs::neighbors::range_calibration_params defaults;
    *params = new cuvsRangeCalibrationParams{.radii                = nullptr,
                                             .n_radii              = 0,
                                             .coverage             = defaults.coverage,
                                             .alpha                = defaults.alpha,
                                             .list_spread_quantile = defaults.list_spread_quantile,
                                             .rule                 = CUVS_RANGE_PROBE_RULE_AUTO};
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationParamsDestroy(cuvsRangeCalibrationParams_t params)
{
  return cuvs::core::translate_exceptions([=] { delete params; });
}

extern "C" cuvsError_t cuvsRangeCalibrationCreate(cuvsRangeCalibration_t* calibration)
{
  return cuvs::core::translate_exceptions([=] { *calibration = new cuvsRangeCalibration{}; });
}

extern "C" cuvsError_t cuvsRangeCalibrationDestroy(cuvsRangeCalibration_t calibration)
{
  return cuvs::core::translate_exceptions([=] { delete calibration; });
}

extern "C" cuvsError_t cuvsRangeCalibrationSetUniform(cuvsRangeCalibration_t calibration,
                                                      cuvsDistanceType metric,
                                                      float margin)
{
  return cuvs::core::translate_exceptions([=] {
    calibration_of(calibration) = cuvs::neighbors::make_uniform_range_calibration(
      static_cast<cuvs::distance::DistanceType>(metric), margin);
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationGetNPoints(cuvsRangeCalibration_t calibration,
                                                      uint32_t* n_points)
{
  return cuvs::core::translate_exceptions(
    [=] { *n_points = static_cast<uint32_t>(calibration_of(calibration).radii.size()); });
}

extern "C" cuvsError_t cuvsRangeCalibrationGetPoints(cuvsRangeCalibration_t calibration,
                                                     float* radii,
                                                     float* margins,
                                                     int64_t* n_queries)
{
  return cuvs::core::translate_exceptions([=] {
    const auto& cal = calibration_of(calibration);
    const size_t n  = cal.radii.size();
    if (radii != nullptr) { std::copy(cal.radii.begin(), cal.radii.end(), radii); }
    if (margins != nullptr) { std::copy(cal.margins.begin(), cal.margins.end(), margins); }
    if (n_queries != nullptr) {
      for (size_t i = 0; i < n; i++) {
        n_queries[i] = i < cal.n_queries.size() ? cal.n_queries[i] : 0;
      }
    }
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationGetInfo(cuvsRangeCalibration_t calibration,
                                                   cuvsDistanceType* metric,
                                                   double* coverage,
                                                   double* alpha,
                                                   cuvsRangeProbeRule* rule)
{
  return cuvs::core::translate_exceptions([=] {
    const auto& cal = calibration_of(calibration);
    if (metric != nullptr) { *metric = static_cast<cuvsDistanceType>(cal.metric); }
    if (coverage != nullptr) { *coverage = cal.coverage; }
    if (alpha != nullptr) { *alpha = cal.alpha; }
    if (rule != nullptr) { *rule = static_cast<cuvsRangeProbeRule>(cal.rule); }
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationGetListSpreads(cuvsRangeCalibration_t calibration,
                                                          uint32_t* n_lists,
                                                          float* list_spreads)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(n_lists != nullptr, "n_lists must not be NULL");
    const auto& cal = calibration_of(calibration);
    *n_lists        = static_cast<uint32_t>(cal.list_spreads.size());
    if (list_spreads != nullptr) {
      std::copy(cal.list_spreads.begin(), cal.list_spreads.end(), list_spreads);
    }
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationSerialize(cuvsResources_t res,
                                                     const char* filename,
                                                     cuvsRangeCalibration_t calibration)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    std::ofstream os(filename, std::ios::out | std::ios::binary);
    RAFT_EXPECTS(os.good(), "Cannot open file %s", filename);
    cuvs::neighbors::serialize_range_calibration(*res_ptr, os, calibration_of(calibration));
    os.close();
    RAFT_EXPECTS(os.good(), "Cannot write file %s", filename);
  });
}

extern "C" cuvsError_t cuvsRangeCalibrationDeserialize(cuvsResources_t res,
                                                       const char* filename,
                                                       cuvsRangeCalibration_t calibration)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    auto& cal    = calibration_of(calibration);
    std::ifstream is(filename, std::ios::in | std::ios::binary);
    RAFT_EXPECTS(is.good(), "Cannot open file %s", filename);
    cuvs::neighbors::deserialize_range_calibration(*res_ptr, is, &cal);
  });
}

extern "C" cuvsError_t cuvsComputeProbeMargins(cuvsResources_t res,
                                               cuvsRangeCalibration_t calibration,
                                               DLManagedTensor* radii,
                                               DLManagedTensor* margins,
                                               DLManagedTensor* list_spreads)
{
  return cuvs::core::translate_exceptions([=] {
    namespace rc  = cuvs::neighbors::range_c;
    auto res_ptr  = reinterpret_cast<raft::resources*>(res);
    auto radii_v  = rc::device_vector<const float>(radii, "radii");
    auto margin_v = rc::device_vector<float>(margins, "margins");
    if (list_spreads == nullptr) {
      cuvs::neighbors::compute_probe_margins(
        *res_ptr, calibration_of(calibration), radii_v, margin_v);
    } else {
      cuvs::neighbors::compute_probe_margins(*res_ptr,
                                             calibration_of(calibration),
                                             radii_v,
                                             margin_v,
                                             rc::device_vector<float>(list_spreads, "list_spreads"));
    }
  });
}
