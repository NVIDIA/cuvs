#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cython: language_level=3

from libc.stdint cimport int64_t, uint32_t

from cuvs.common.c_api cimport cuvsError_t, cuvsResources_t
from cuvs.common.cydlpack cimport DLManagedTensor
from cuvs.distance_type cimport cuvsDistanceType


cdef extern from "cuvs/neighbors/range_search.h" nogil:

    ctypedef enum cuvsRangeStatus:
        CUVS_RANGE_COMPLETE
        CUVS_RANGE_OVERFLOW
        CUVS_RANGE_INCOMPLETE
        CUVS_RANGE_TRUNCATED

    ctypedef enum cuvsRangeSelect:
        CUVS_RANGE_SELECT_ANY
        CUVS_RANGE_SELECT_BEST

    ctypedef enum cuvsRangeProbeRule:
        CUVS_RANGE_PROBE_RULE_GAP
        CUVS_RANGE_PROBE_RULE_CAP
        CUVS_RANGE_PROBE_RULE_AUTO

    ctypedef struct cuvsRangeResult:
        pass

    ctypedef cuvsRangeResult* cuvsRangeResult_t

    cuvsError_t cuvsRangeResultCreate(cuvsRangeResult_t* result)

    cuvsError_t cuvsRangeResultDestroy(cuvsRangeResult_t result)

    cuvsError_t cuvsRangeResultGetNQueries(cuvsRangeResult_t result,
                                           int64_t* n_queries)

    cuvsError_t cuvsRangeResultGetNnz(cuvsRangeResult_t result, int64_t* nnz)

    cuvsError_t cuvsRangeResultGetRowOffsets(cuvsRangeResult_t result,
                                             DLManagedTensor* row_offsets)

    cuvsError_t cuvsRangeResultGetIndices(cuvsRangeResult_t result,
                                          DLManagedTensor* indices)

    cuvsError_t cuvsRangeResultGetDistances(cuvsRangeResult_t result,
                                            DLManagedTensor* distances)

    ctypedef struct cuvsRangeCalibrationParams:
        const float* radii
        uint32_t n_radii
        double coverage
        double alpha
        double list_spread_quantile
        cuvsRangeProbeRule rule

    ctypedef cuvsRangeCalibrationParams* cuvsRangeCalibrationParams_t

    cuvsError_t cuvsRangeCalibrationParamsCreate(
        cuvsRangeCalibrationParams_t* params)

    cuvsError_t cuvsRangeCalibrationParamsDestroy(
        cuvsRangeCalibrationParams_t params)

    ctypedef struct cuvsRangeCalibration:
        pass

    ctypedef cuvsRangeCalibration* cuvsRangeCalibration_t

    cuvsError_t cuvsRangeCalibrationCreate(cuvsRangeCalibration_t* calibration)

    cuvsError_t cuvsRangeCalibrationDestroy(cuvsRangeCalibration_t calibration)

    cuvsError_t cuvsRangeCalibrationSetUniform(
        cuvsRangeCalibration_t calibration,
        cuvsDistanceType metric,
        float margin)

    cuvsError_t cuvsRangeCalibrationGetNPoints(
        cuvsRangeCalibration_t calibration, uint32_t* n_points)

    cuvsError_t cuvsRangeCalibrationGetPoints(
        cuvsRangeCalibration_t calibration,
        float* radii,
        float* margins,
        int64_t* n_queries)

    cuvsError_t cuvsRangeCalibrationGetInfo(
        cuvsRangeCalibration_t calibration,
        cuvsDistanceType* metric,
        double* coverage,
        double* alpha,
        cuvsRangeProbeRule* rule)

    cuvsError_t cuvsRangeCalibrationGetListSpreads(
        cuvsRangeCalibration_t calibration,
        uint32_t* n_lists,
        float* list_spreads)

    cuvsError_t cuvsRangeCalibrationSerialize(
        cuvsResources_t res,
        const char* filename,
        cuvsRangeCalibration_t calibration)

    cuvsError_t cuvsRangeCalibrationDeserialize(
        cuvsResources_t res,
        const char* filename,
        cuvsRangeCalibration_t calibration)

    cuvsError_t cuvsComputeProbeMargins(cuvsResources_t res,
                                        cuvsRangeCalibration_t calibration,
                                        DLManagedTensor* radii,
                                        DLManagedTensor* margins,
                                        DLManagedTensor* list_spreads)


cdef class RangeCalibration:
    cdef cuvsRangeCalibration_t calibration


# Shared by the range-search bindings of the indexes: copies component
# `which` (0: row offsets, 1: indices, 2: distances) of an owning result into
# the device array `out` (stream-ordered).
cdef _copy_range_result(cuvsResources_t res, cuvsRangeResult_t result,
                        int which, out)
