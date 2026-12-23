#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cython: language_level=3

from libc.stdint cimport int64_t, uint32_t, uintptr_t
from libcpp cimport bool

from cuvs.common.c_api cimport cuvsError_t, cuvsResources_t
from cuvs.common.cydlpack cimport DLDataType, DLManagedTensor
from cuvs.distance_type cimport cuvsDistanceType
from cuvs.neighbors.filters.filters cimport cuvsFilter
from cuvs.neighbors.range_calibration.range_calibration cimport (
    cuvsRangeCalibration_t,
    cuvsRangeCalibrationParams_t,
    cuvsRangeResult_t,
    cuvsRangeSelect,
)


cdef extern from "cuvs/neighbors/ivf_flat.h" nogil:

    ctypedef struct cuvsIvfFlatIndexParams:
        cuvsDistanceType metric
        float metric_arg
        bool add_data_on_build
        uint32_t n_lists
        uint32_t kmeans_n_iters
        double kmeans_trainset_fraction
        bool adaptive_centers
        bool conservative_memory_allocation

    ctypedef cuvsIvfFlatIndexParams* cuvsIvfFlatIndexParams_t

    ctypedef struct cuvsIvfFlatSearchParams:
        uint32_t n_probes

    ctypedef cuvsIvfFlatSearchParams* cuvsIvfFlatSearchParams_t

    ctypedef struct cuvsIvfFlatIndex:
        uintptr_t addr
        DLDataType dtype

    ctypedef cuvsIvfFlatIndex* cuvsIvfFlatIndex_t

    cuvsError_t cuvsIvfFlatIndexParamsCreate(cuvsIvfFlatIndexParams_t* params)

    cuvsError_t cuvsIvfFlatIndexParamsDestroy(cuvsIvfFlatIndexParams_t index)

    cuvsError_t cuvsIvfFlatSearchParamsCreate(
        cuvsIvfFlatSearchParams_t* params)

    cuvsError_t cuvsIvfFlatSearchParamsDestroy(cuvsIvfFlatSearchParams_t index)

    cuvsError_t cuvsIvfFlatIndexCreate(cuvsIvfFlatIndex_t* index)

    cuvsError_t cuvsIvfFlatIndexDestroy(cuvsIvfFlatIndex_t index)

    cuvsError_t cuvsIvfFlatIndexGetNLists(cuvsIvfFlatIndex_t index,
                                          int64_t * n_lists)

    cuvsError_t cuvsIvfFlatIndexGetDim(cuvsIvfFlatIndex_t index, int64_t * dim)

    cuvsError_t cuvsIvfFlatIndexGetCenters(cuvsIvfFlatIndex_t index,
                                           DLManagedTensor * centers)

    cuvsError_t cuvsIvfFlatBuild(cuvsResources_t res,
                                 cuvsIvfFlatIndexParams* params,
                                 DLManagedTensor* dataset,
                                 cuvsIvfFlatIndex_t index) except +

    cuvsError_t cuvsIvfFlatSearch(cuvsResources_t res,
                                  cuvsIvfFlatSearchParams* params,
                                  cuvsIvfFlatIndex_t index,
                                  DLManagedTensor* queries,
                                  DLManagedTensor* neighbors,
                                  DLManagedTensor* distances,
                                  cuvsFilter filter) except +

    cuvsError_t cuvsIvfFlatSerialize(cuvsResources_t res,
                                     const char * filename,
                                     cuvsIvfFlatIndex_t index) except +

    cuvsError_t cuvsIvfFlatDeserialize(cuvsResources_t res,
                                       const char * filename,
                                       cuvsIvfFlatIndex_t index) except +

    cuvsError_t cuvsIvfFlatExtend(cuvsResources_t res,
                                  DLManagedTensor* new_vectors,
                                  DLManagedTensor* new_indices,
                                  cuvsIvfFlatIndex_t index)

    ctypedef struct cuvsIvfFlatRangeSearchParams:
        int64_t capacity_hint
        int64_t max_k
        cuvsRangeSelect select

    ctypedef cuvsIvfFlatRangeSearchParams* cuvsIvfFlatRangeSearchParams_t

    cuvsError_t cuvsIvfFlatRangeSearchParamsCreate(
        cuvsIvfFlatRangeSearchParams_t* params)

    cuvsError_t cuvsIvfFlatRangeSearchParamsDestroy(
        cuvsIvfFlatRangeSearchParams_t params)

    cuvsError_t cuvsIvfFlatRangeSearch(cuvsResources_t res,
                                       cuvsIvfFlatRangeSearchParams* params,
                                       cuvsIvfFlatIndex_t index,
                                       DLManagedTensor* queries,
                                       DLManagedTensor* radii,
                                       DLManagedTensor* probe_margins,
                                       DLManagedTensor* probe_list_spreads,
                                       DLManagedTensor* row_offsets,
                                       DLManagedTensor* indices,
                                       DLManagedTensor* distances,
                                       DLManagedTensor* n_neighbors,
                                       DLManagedTensor* status,
                                       DLManagedTensor* total_neighbors,
                                       cuvsFilter filter) except +

    cuvsError_t cuvsIvfFlatRangeSearchAlloc(
        cuvsResources_t res,
        cuvsIvfFlatRangeSearchParams* params,
        cuvsIvfFlatIndex_t index,
        DLManagedTensor* queries,
        DLManagedTensor* radii,
        DLManagedTensor* probe_margins,
        DLManagedTensor* probe_list_spreads,
        cuvsRangeResult_t result,
        DLManagedTensor* status,
        DLManagedTensor* total_neighbors,
        cuvsFilter filter) except +

    cuvsError_t cuvsIvfFlatCalibrateRange(
        cuvsResources_t res,
        cuvsRangeCalibrationParams_t params,
        cuvsIvfFlatIndex_t index,
        DLManagedTensor* queries,
        DLManagedTensor* gt_offsets,
        DLManagedTensor* gt_indices,
        DLManagedTensor* gt_distances,
        cuvsRangeCalibration_t calibration) except +

    cuvsError_t cuvsIvfFlatIsCalibrationOf(
        cuvsResources_t res,
        cuvsRangeCalibration_t calibration,
        cuvsIvfFlatIndex_t index,
        bool* is_calibration)


cdef class IndexParams:
    cdef cuvsIvfFlatIndexParams* params

cdef class SearchParams:
    cdef cuvsIvfFlatSearchParams* params

cdef class RangeSearchParams:
    cdef cuvsIvfFlatRangeSearchParams* params
