/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuda_runtime.h>
#include <dlpack/dlpack.h>
#include <stdbool.h>
#include <stdint.h>

#include <cuvs/core/export.h>

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @defgroup error_c cuVS Error Messages
 * @{
 */
/**
 * @brief An enum denoting error statuses for function calls
 *
 */
typedef enum { CUVS_ERROR = 0, CUVS_SUCCESS = 1 } cuvsError_t;

/** @brief Returns a string describing the last seen error on this thread, or
 *         NULL if the last function succeeded.
 */
CUVS_EXPORT const char* cuvsGetLastErrorText();

/**
 * @brief Sets a string describing an error seen on the thread. Passing NULL
 *        clears any previously seen error message.
 */
CUVS_EXPORT void cuvsSetLastErrorText(const char* error);

/** @} */

/**
 * @defgroup log_c cuVS Logging
 * @{
 */

/**
 * @brief An enum denoting log levels
 *
 */
typedef enum {
  CUVS_LOG_LEVEL_TRACE    = 0,
  CUVS_LOG_LEVEL_DEBUG    = 1,
  CUVS_LOG_LEVEL_INFO     = 2,
  CUVS_LOG_LEVEL_WARN     = 3,
  CUVS_LOG_LEVEL_ERROR    = 4,
  CUVS_LOG_LEVEL_CRITICAL = 5,
  CUVS_LOG_LEVEL_OFF      = 6
} cuvsLogLevel_t;

/** @brief Returns the current log level
 */
CUVS_EXPORT cuvsLogLevel_t cuvsGetLogLevel();

/** @brief Sets the log level
 */
CUVS_EXPORT void cuvsSetLogLevel(cuvsLogLevel_t);

/** @} */

/**
 * @defgroup resources_c cuVS Resources Handle
 * @{
 */

/**
 * @brief An opaque C handle for C++ type `raft::resources`
 *
 */
typedef uintptr_t cuvsResources_t;

/**
 * @brief Create an Initialized opaque C handle for C++ type `raft::resources`
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesCreate(cuvsResources_t* res);

/**
 * @brief Create an opaque C handle for C++ type `raft::resources` whose memory
 *        allocations are tracked and written as CSV samples from a background
 *        thread.
 *
 * The returned handle wraps all reachable memory resources (host, pinned,
 * managed, device, workspace, large_workspace) with allocation-tracking
 * adaptors and replaces the global host and device memory resources for the
 * lifetime of the handle. It can be used with single-GPU operations that
 * accept a ::cuvsResources_t, except ::cuvsResourcesSetMemoryPool. The CSV
 * reporter is stopped and the global memory resources are restored when the
 * handle is destroyed via ::cuvsResourcesDestroy.
 *
 * @param[out] res                 cuvsResources_t opaque C handle
 * @param[in]  csv_path            Path to the output CSV file
 *                                 (created/truncated). Must be a non-empty,
 *                                 null-terminated UTF-8 string.
 * @param[in]  sample_interval_ms  Minimum time in milliseconds between
 *                                 successive CSV samples. Pass 10 to match the
 *                                 C++ default.
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesCreateWithMemoryTracking(cuvsResources_t* res,
                                                              const char* csv_path,
                                                              int64_t sample_interval_ms);

/**
 * @brief Destroy and de-allocate opaque C handle for C++ type `raft::resources`
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesDestroy(cuvsResources_t res);

/**
 * @brief Set a memory pool on the device used by these resources
 *
 * Call before the handle's first operation that configures or uses a workspace
 * or large workspace resource. RAFT captures the allocator when either resource
 * is registered, so later device pool changes are rejected. Only handles
 * created by ::cuvsResourcesCreate are supported. Passing a handle created by
 * ::cuvsResourcesCreateWithMemoryTracking returns CUVS_ERROR.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] percent_of_free_memory Percentage of free device memory to allocate for the pool
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesSetMemoryPool(cuvsResources_t res,
                                                   int percent_of_free_memory);

/**
 * @brief Set a CUDA stream pool on these resources
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] num_streams Number of non-blocking CUDA streams in the pool
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesSetStreamPool(cuvsResources_t res, size_t num_streams);

/**
 * @brief Set cudaStream_t on cuvsResources_t to queue CUDA kernels on APIs
 *        that accept a cuvsResources_t handle
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] stream cudaStream_t stream to queue CUDA kernels
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsStreamSet(cuvsResources_t res, cudaStream_t stream);

/**
 * @brief Get the cudaStream_t from a cuvsResources_t
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[out] stream cudaStream_t stream to queue CUDA kernels
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsStreamGet(cuvsResources_t res, cudaStream_t* stream);

/**
 * @brief Syncs the current CUDA stream on the resources object
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsStreamSync(cuvsResources_t res);

/**
 * @brief Get the id of the device associated with this cuvsResources_t
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[out] device_id int the id of the device associated with res
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsDeviceIdGet(cuvsResources_t res, int* device_id);

/**
 * @brief Configure the temporary workspace on this resources object as an uncapped pool, backed
 *        by the current device memory resource. After the initial reservation is allocated on
 *        first use, subsequent calls to cuvsRMMAlloc / cuvsRMMFree on the same resources handle
 *        hit the pool cache rather than calling cudaMallocAsync / cudaFreeAsync, reducing CUDA
 *        context lock contention under concurrent query threads. The pool grows without shrinking:
 *        freed allocations are returned to the pool rather than to the device, so the pool's
 *        high-water mark only increases until the resources object is destroyed.
 *
 * @param[in] res                cuvsResources_t opaque C handle
 * @param[in] initial_size_bytes initial pool reservation in bytes; size to cover the
 *                               steady-state working set to avoid growth after warmup
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesSetWorkspacePool(cuvsResources_t res,
                                                      size_t initial_size_bytes);

/**
 * @brief Create an Initialized opaque C handle for C++ type `raft::device_resources_snmg`
 *        for multi-GPU operations
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsMultiGpuResourcesCreate(cuvsResources_t* res);

/**
 * @brief Create an Initialized opaque C handle for C++ type `raft::device_resources_snmg`
 *        for multi-GPU operations with specific device IDs
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] device_ids DLManagedTensor* containing device IDs to use
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsMultiGpuResourcesCreateWithDeviceIds(cuvsResources_t* res,
                                                     DLManagedTensor* device_ids);

/**
 * @brief Destroy and de-allocate opaque C handle for C++ type `raft::device_resources_snmg`
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsMultiGpuResourcesDestroy(cuvsResources_t res);

/**
 * @brief Set a memory pool on all devices managed by the multi-GPU resources
 *
 * Call before the first operation that configures or uses a workspace or large
 * workspace resource on the handle or any managed device. RAFT captures the
 * allocator when either resource is registered, so later pool changes are rejected.
 *
 * @param[in] res cuvsResources_t opaque C handle for multi-GPU resources
 * @param[in] percent_of_free_memory Percent of free memory to allocate for the pool
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsMultiGpuResourcesSetMemoryPool(cuvsResources_t res, int percent_of_free_memory);

/**
 * @brief Set a CUDA stream pool on all devices managed by the multi-GPU resources
 *
 * @param[in] res cuvsResources_t opaque C handle for multi-GPU resources
 * @param[in] num_streams Number of CUDA streams in each device's pool
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsMultiGpuResourcesSetStreamPool(cuvsResources_t res,
                                                           size_t num_streams);
/** @} */

/**
 * @defgroup memory_c cuVS Memory Allocation
 * @{
 */

/**
 * @brief Allocates device memory using RMM
 *
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[out] ptr Pointer to allocated device memory
 * @param[in] bytes Size in bytes to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMAlloc(cuvsResources_t res, void** ptr, size_t bytes);

/**
 * @brief Deallocates device memory using RMM
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] ptr Pointer to allocated device memory to free
 * @param[in] bytes Size in bytes to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMFree(cuvsResources_t res, void* ptr, size_t bytes);

/**
 * @brief Switches the working memory resource to use the RMM pool memory resource, which will
 * bypass unnecessary synchronizations by allocating a chunk of device memory up front and carving
 * that up for temporary memory allocations within algorithms. Be aware that this function will
 * change the memory resource for the whole process and the new memory resource will be used until
 * explicitly changed.
 *
 * @param[in] initial_pool_size_percent The initial pool size as a percentage of the total
 * available memory
 * @param[in] max_pool_size_percent The maximum pool size as a percentage of the total
 * available memory
 * @param[in] managed Whether to use a managed memory resource as upstream resource or not
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMPoolMemoryResourceEnable(int initial_pool_size_percent,
                                            int max_pool_size_percent,
                                            bool managed);
/**
 * @brief Switches the working memory resource to use stream-ordered asynchronous allocation
 * (cudaMallocAsync / cudaFreeAsync). Unlike the pool resource, this resource returns memory to
 * the stream immediately without blocking the CPU, eliminating device-wide synchronization on
 * deallocation. This is especially beneficial when multiple CAGRA searches run concurrently on
 * separate CUDA streams, because the internal workspace allocations no longer serialize kernel
 * launches. Be aware that this function will change the memory resource for the whole process
 * and the new memory resource will be used until explicitly changed.
 *
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMAsyncMemoryResourceEnable();

/**
 * @brief Resets the memory resource to use the default memory resource (cuda_memory_resource)
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMMemoryResourceReset();

/**
 * @brief An opaque handle for one pinned host memory pool.
 *
 * Not tied to a CUDA device. May be used from any thread. cuvsRMMHostAlloc does not use it.
 */
typedef uintptr_t cuvsPinnedMemoryPool_t;

/**
 * @brief Creates a pinned host pool.
 *
 * initial_pool_size_bytes are reserved here. The pool grows on demand up to
 * max_pool_size_bytes, which must be at least initial_pool_size_bytes. CUDA may round that
 * maximum up to the pool's allocation chunk. An allocation that does not fit within the rounded
 * maximum returns an error and does not fall back to cudaMallocHost. Destroy drops this handle.
 * The pool is released when its last copy is gone; a cuvsResources_t that was given the pool
 * holds its own copy.
 *
 * @param[out] pool The new pool handle
 * @param[in] initial_pool_size_bytes Bytes reserved at creation
 * @param[in] max_pool_size_bytes Requested maximum size, in bytes. CUDA may round it up.
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsPinnedMemoryPoolCreate(cuvsPinnedMemoryPool_t* pool,
                                                   size_t initial_pool_size_bytes,
                                                   size_t max_pool_size_bytes);

/**
 * @brief Drops a pool handle from cuvsPinnedMemoryPoolCreate.
 * @param[in] pool Pool handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsPinnedMemoryPoolDestroy(cuvsPinnedMemoryPool_t pool);

/**
 * @brief Allocates pinned host memory from a pool.
 * @param[in] pool Pool handle
 * @param[out] ptr Pointer to the allocated memory
 * @param[in] bytes Size in bytes to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsPinnedMemoryPoolAlloc(cuvsPinnedMemoryPool_t pool,
                                                  void** ptr,
                                                  size_t bytes);

/**
 * @brief Returns memory to the pool it was allocated from.
 * @param[in] pool Pool handle that produced ptr
 * @param[in] ptr Pointer from cuvsPinnedMemoryPoolAlloc on this pool
 * @param[in] bytes Size passed to cuvsPinnedMemoryPoolAlloc
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsPinnedMemoryPoolFree(cuvsPinnedMemoryPool_t pool,
                                                 void* ptr,
                                                 size_t bytes);

/**
 * @brief Makes pinned allocations on this cuvsResources_t use the pool.
 *
 * cuVS calls that take this resources, and cuvsResourcesPinnedAlloc, then draw from the pool and
 * share its maximum. The caller's handle stays valid. cuvsRMMHostAlloc is unchanged. Not calling
 * this leaves internal pinned allocations on one cudaMallocHost per call. Free outstanding
 * cuvsResourcesPinnedAlloc pointers on this resources first. cuvsResourcesPinnedFree uses the
 * allocator installed at free time, and cuVS internals do the same.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] pool Pool handle
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesSetPinnedMemoryPool(cuvsResources_t res,
                                                         cuvsPinnedMemoryPool_t pool);

/**
 * @brief Allocates pinned host memory through a cuvsResources_t.
 *
 * Uses the pool set by cuvsResourcesSetPinnedMemoryPool, or one cudaMallocHost per call if none
 * was set.
 * @param[in] res cuvsResources_t opaque C handle
 * @param[out] ptr Pointer to the allocated memory
 * @param[in] bytes Size in bytes to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesPinnedAlloc(cuvsResources_t res, void** ptr, size_t bytes);

/**
 * @brief Frees pinned host memory allocated by cuvsResourcesPinnedAlloc on this resources.
 *
 * Uses the pinned allocator installed on this resources at free time.
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] ptr Pointer from cuvsResourcesPinnedAlloc
 * @param[in] bytes Size passed to cuvsResourcesPinnedAlloc
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsResourcesPinnedFree(cuvsResources_t res, void* ptr, size_t bytes);

/**
 * @brief Allocates pinned memory on the host using RMM, one cudaHostAlloc per call.
 * @param[out] ptr Pointer to allocated host memory
 * @param[in] bytes Size in bytes to allocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMHostAlloc(void** ptr, size_t bytes);

/**
 * @brief Deallocates pinned memory on the host using RMM.
 * @param[in] ptr Pointer to allocated host memory to free
 * @param[in] bytes Size in bytes to deallocate
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsRMMHostFree(void* ptr, size_t bytes);

/**
 * @brief Get the version of the cuVS library
 * @param[out] major Major version
 * @param[out] minor Minor version
 * @param[out] patch Patch version
 * @return cuvsError_t
 */
CUVS_EXPORT cuvsError_t cuvsVersionGet(uint16_t* major, uint16_t* minor, uint16_t* patch);

/**
 * @brief Copy a matrix
 *
 * This function copies a matrix from dst to src. This lets you copy a matrix
 * from device memory to host memory (or vice versa), while accounting for
 * differences in strides.
 *
 * Both src and dst must have the same shape and dtype, but can have different
 * strides and device type. The memory for the output dst tensor must already be
 * allocated and the tensor initialized.
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] src Pointer to DLManagedTensor to copy
 * @param[out] dst Pointer to DLManagedTensor to receive copy of data
 */
CUVS_EXPORT cuvsError_t cuvsMatrixCopy(cuvsResources_t res, DLManagedTensor* src, DLManagedTensor* dst);

/**
 * @brief Slices rows from a matrix
 *
 * @param[in] res cuvsResources_t opaque C handle
 * @param[in] src Pointer to DLManagedTensor to copy
 * @param[in] start First row index to include in the output
 * @param[in] end Last row index to include in the output
 * @param[out] dst Pointer to DLManagedTensor to receive slice from matrix
 */
CUVS_EXPORT cuvsError_t cuvsMatrixSliceRows(
  cuvsResources_t res, DLManagedTensor* src, int64_t start, int64_t end, DLManagedTensor* dst);
/** @} */

#ifdef __cplusplus
}
#endif
