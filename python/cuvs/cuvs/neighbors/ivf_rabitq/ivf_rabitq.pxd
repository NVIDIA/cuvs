#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cython: language_level=3

from libc.stdint cimport int64_t, uint32_t, uint64_t
from libcpp cimport bool

from cuvs.cluster.kmeans.kmeans cimport cuvsKMeansType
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


cdef extern from "cuvs/neighbors/ivf_rabitq_bitplane.h" nogil:

    enum: CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS

    ctypedef enum cuvsIvfRabitqBitplaneRotation:
        CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR
        CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC

    ctypedef enum cuvsIvfRabitqBitplanePlacement:
        CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE
        CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST

    ctypedef enum cuvsIvfRabitqBitplaneLevelPlacement:
        CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE
        CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST
        CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE

    ctypedef enum cuvsIvfRabitqBitplaneFactorDtype:
        CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT32
        CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16

    ctypedef enum cuvsIvfRabitqBitplaneRecordLayout:
        CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED
        CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED

    ctypedef enum cuvsIvfRabitqBitplaneScanKernel:
        CUVS_IVF_RABITQ_BITPLANE_SCAN_AUTO
        CUVS_IVF_RABITQ_BITPLANE_SCAN_DP4A
        CUVS_IVF_RABITQ_BITPLANE_SCAN_MMA

    ctypedef enum cuvsIvfRabitqBitplaneIoMode:
        CUVS_IVF_RABITQ_BITPLANE_IO_PINNED
        CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED
        CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT

    ctypedef enum cuvsIvfRabitqBitplaneRowOrder:
        CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET
        CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX

    ctypedef struct cuvsIvfRabitqBitplaneIndexParams:
        cuvsDistanceType metric
        uint32_t n_lists
        uint32_t bits_per_dim
        uint32_t n_levels
        uint32_t level_bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        cuvsIvfRabitqBitplaneFactorDtype level0_factors
        cuvsIvfRabitqBitplaneRecordLayout refine_records
        uint32_t kmeans_n_iters
        cuvsKMeansType kmeans_type
        uint32_t max_train_points_per_cluster
        cuvsIvfRabitqBitplaneRotation rotation
        bool fast_quantize
        uint64_t seed
        uint32_t device_levels
        cuvsIvfRabitqBitplanePlacement id_map
        int64_t batch_size
        const char* row_file_path

    ctypedef cuvsIvfRabitqBitplaneIndexParams* \
        cuvsIvfRabitqBitplaneIndexParams_t

    cuvsError_t cuvsIvfRabitqBitplaneIndexParamsCreate(
        cuvsIvfRabitqBitplaneIndexParams_t* params)

    cuvsError_t cuvsIvfRabitqBitplaneIndexParamsDestroy(
        cuvsIvfRabitqBitplaneIndexParams_t params)

    ctypedef struct cuvsIvfRabitqBitplaneRangeSearchParams:
        double failure_probability
        bool exact
        int64_t band_capacity
        int64_t max_batch
        int64_t capacity_hint
        cuvsIvfRabitqBitplaneScanKernel kernel
        uint32_t scan_group_size
        int64_t max_k
        cuvsRangeSelect select
        bool exact_totals
        bool exact_regroup

    ctypedef cuvsIvfRabitqBitplaneRangeSearchParams* \
        cuvsIvfRabitqBitplaneRangeSearchParams_t

    cuvsError_t cuvsIvfRabitqBitplaneRangeSearchParamsCreate(
        cuvsIvfRabitqBitplaneRangeSearchParams_t* params)

    cuvsError_t cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(
        cuvsIvfRabitqBitplaneRangeSearchParams_t params)

    ctypedef struct cuvsIvfRabitqBitplaneIndex:
        pass

    ctypedef cuvsIvfRabitqBitplaneIndex* cuvsIvfRabitqBitplaneIndex_t

    cuvsError_t cuvsIvfRabitqBitplaneIndexCreate(
        cuvsIvfRabitqBitplaneIndex_t* index)

    cuvsError_t cuvsIvfRabitqBitplaneIndexDestroy(
        cuvsIvfRabitqBitplaneIndex_t index)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetDtype(
        cuvsIvfRabitqBitplaneIndex_t index, DLDataType* dtype)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetMetric(
        cuvsIvfRabitqBitplaneIndex_t index, cuvsDistanceType* metric)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetSize(
        cuvsIvfRabitqBitplaneIndex_t index, int64_t* size)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetDim(
        cuvsIvfRabitqBitplaneIndex_t index, int64_t* dim)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetNLists(
        cuvsIvfRabitqBitplaneIndex_t index, int64_t* n_lists)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetLevelBits(
        cuvsIvfRabitqBitplaneIndex_t index,
        uint32_t* n_levels,
        uint32_t* level_bits)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetPlacement(
        cuvsIvfRabitqBitplaneIndex_t index,
        uint32_t* device_levels,
        uint32_t* host_levels,
        cuvsIvfRabitqBitplanePlacement* id_map)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(
        cuvsIvfRabitqBitplaneIndex_t index,
        cuvsIvfRabitqBitplaneRecordLayout* refine_records)

    cuvsError_t cuvsIvfRabitqBitplaneIndexHasRows(
        cuvsIvfRabitqBitplaneIndex_t index, bool* has_rows)

    cuvsError_t cuvsIvfRabitqBitplaneBuild(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndexParams_t params,
        DLManagedTensor* dataset,
        cuvsIvfRabitqBitplaneIndex_t index) except +

    cuvsError_t cuvsIvfRabitqBitplaneUpdateRows(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndex_t index,
        DLManagedTensor* rows,
        cuvsIvfRabitqBitplaneRowOrder order)

    cuvsError_t cuvsIvfRabitqBitplaneUpdateRowsFromFile(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndex_t index,
        const char* path,
        uint64_t offset,
        cuvsIvfRabitqBitplaneIoMode io_mode,
        cuvsIvfRabitqBitplaneRowOrder order,
        uint32_t io_threads)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetRowsOrder(
        cuvsIvfRabitqBitplaneIndex_t index,
        cuvsIvfRabitqBitplaneRowOrder* order)

    cuvsError_t cuvsIvfRabitqBitplaneReorderRows(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndex_t index,
        const char* path,
        uint64_t offset,
        cuvsIvfRabitqBitplaneIoMode io_mode,
        uint32_t io_threads,
        const char* out_path,
        uint64_t buffer_bytes)

    ctypedef struct cuvsIvfRabitqBitplaneLevelFile:
        const char* path
        cuvsIvfRabitqBitplaneIoMode io_mode
        uint32_t io_threads
        uint32_t host_levels

    cuvsError_t cuvsIvfRabitqBitplaneUpdateLevels(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndex_t index,
        const cuvsIvfRabitqBitplaneLevelFile* file)

    cuvsError_t cuvsIvfRabitqBitplaneWriteLevelFile(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndex_t index,
        const char* path)

    cuvsError_t cuvsIvfRabitqBitplaneIndexGetPinnedBytes(
        cuvsIvfRabitqBitplaneIndex_t index, uint64_t* pinned_bytes)

    cuvsError_t cuvsIvfRabitqBitplaneRowPositions(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneIndex_t index,
        DLManagedTensor* ids,
        DLManagedTensor* positions)

    cuvsError_t cuvsIvfRabitqBitplaneRangeSearch(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneRangeSearchParams_t params,
        cuvsIvfRabitqBitplaneIndex_t index,
        DLManagedTensor* queries,
        DLManagedTensor* radii,
        DLManagedTensor* probe_margins,
        DLManagedTensor* row_offsets,
        DLManagedTensor* indices,
        DLManagedTensor* distances,
        DLManagedTensor* n_neighbors,
        DLManagedTensor* status,
        DLManagedTensor* total_neighbors,
        cuvsFilter filter) except +

    cuvsError_t cuvsIvfRabitqBitplaneRangeSearchAlloc(
        cuvsResources_t res,
        cuvsIvfRabitqBitplaneRangeSearchParams_t params,
        cuvsIvfRabitqBitplaneIndex_t index,
        DLManagedTensor* queries,
        DLManagedTensor* radii,
        DLManagedTensor* probe_margins,
        cuvsRangeResult_t result,
        DLManagedTensor* status,
        DLManagedTensor* total_neighbors,
        cuvsFilter filter) except +

    cuvsError_t cuvsIvfRabitqBitplaneCalibrateRange(
        cuvsResources_t res,
        cuvsRangeCalibrationParams_t params,
        cuvsIvfRabitqBitplaneIndex_t index,
        DLManagedTensor* queries,
        DLManagedTensor* gt_offsets,
        DLManagedTensor* gt_indices,
        DLManagedTensor* gt_distances,
        cuvsRangeCalibration_t calibration) except +

    cuvsError_t cuvsIvfRabitqBitplaneIsCalibrationOf(
        cuvsResources_t res,
        cuvsRangeCalibration_t calibration,
        cuvsIvfRabitqBitplaneIndex_t index,
        bool* is_calibration)

    cuvsError_t cuvsIvfRabitqBitplaneSerialize(
        cuvsResources_t res,
        const char* filename,
        cuvsIvfRabitqBitplaneIndex_t index)

    cuvsError_t cuvsIvfRabitqBitplaneDeserialize(
        cuvsResources_t res,
        const char* filename,
        cuvsIvfRabitqBitplaneIndex_t index)

    cuvsError_t cuvsIvfRabitqBitplaneDeserializeWithPlacement(
        cuvsResources_t res,
        const char* filename,
        const uint32_t* device_levels,
        const cuvsIvfRabitqBitplanePlacement* id_map,
        const cuvsIvfRabitqBitplaneLevelFile* levels,
        cuvsIvfRabitqBitplaneIndex_t index)

    ctypedef struct cuvsIvfRabitqBitplaneSearchWorkspace:
        int64_t batch
        uint32_t group
        uint64_t band_bytes
        uint64_t plan_bytes
        uint64_t query_bytes
        uint64_t regroup_bytes
        uint64_t total_bytes
        uint64_t owning_bytes

    ctypedef struct cuvsIvfRabitqBitplaneMemory:
        uint32_t n_levels
        uint32_t level_bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        uint64_t level_code_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        uint64_t level_factor_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        uint64_t level_padding_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        uint32_t level_record_bytes[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        cuvsIvfRabitqBitplaneLevelPlacement level_placement[
            CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        uint64_t device_bytes
        uint64_t host_bytes
        uint64_t file_bytes
        uint64_t row_bytes
        bool has_search
        cuvsIvfRabitqBitplaneSearchWorkspace search

    cuvsError_t cuvsIvfRabitqBitplaneEstimateMemory(
        cuvsIvfRabitqBitplaneIndexParams_t params,
        int64_t n_rows,
        int64_t dim,
        size_t row_size,
        const uint32_t* host_levels,
        cuvsIvfRabitqBitplaneRangeSearchParams_t search_params,
        int64_t n_queries,
        cuvsIvfRabitqBitplaneMemory* memory)


cdef class BitplaneIndexParams:
    cdef cuvsIvfRabitqBitplaneIndexParams* params
    cdef bytes _row_file_path  # the bytes params.row_file_path points to

cdef class RangeSearchParams:
    cdef cuvsIvfRabitqBitplaneRangeSearchParams* params
