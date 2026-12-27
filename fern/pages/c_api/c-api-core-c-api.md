---
slug: api-reference/c-api-core-c-api
---

# C API

_Source header: `cuvs/core/c_api.h`_

## cuVS Error Messages

<a id="cuvserror-t"></a>
### cuvsError_t

An enum denoting error statuses for function calls

```c
typedef enum {
  CUVS_ERROR = 0,
  CUVS_SUCCESS = 1
} cuvsError_t;
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_ERROR` | `0` |
| `CUVS_SUCCESS` | `1` |

<a id="cuvsgetlasterrortext"></a>
### cuvsGetLastErrorText

Returns a string describing the last seen error on this thread, or NULL if the last function succeeded.

```c
const char* cuvsGetLastErrorText();
```

**Returns**

`const char*`

<a id="cuvssetlasterrortext"></a>
### cuvsSetLastErrorText

Sets a string describing an error seen on the thread. Passing NULL clears any previously seen error message.

```c
void cuvsSetLastErrorText(const char* error);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `error` |  | `const char*` |  |

**Returns**

`void`

## cuVS Logging

<a id="cuvsloglevel-t"></a>
### cuvsLogLevel_t

An enum denoting log levels

```c
typedef enum {
  CUVS_LOG_LEVEL_TRACE = 0,
  CUVS_LOG_LEVEL_DEBUG = 1,
  CUVS_LOG_LEVEL_INFO = 2,
  CUVS_LOG_LEVEL_WARN = 3,
  CUVS_LOG_LEVEL_ERROR = 4,
  CUVS_LOG_LEVEL_CRITICAL = 5,
  CUVS_LOG_LEVEL_OFF = 6
} cuvsLogLevel_t;
```

**Values**

| Name | Value |
| --- | --- |
| `CUVS_LOG_LEVEL_TRACE` | `0` |
| `CUVS_LOG_LEVEL_DEBUG` | `1` |
| `CUVS_LOG_LEVEL_INFO` | `2` |
| `CUVS_LOG_LEVEL_WARN` | `3` |
| `CUVS_LOG_LEVEL_ERROR` | `4` |
| `CUVS_LOG_LEVEL_CRITICAL` | `5` |
| `CUVS_LOG_LEVEL_OFF` | `6` |

<a id="cuvsgetloglevel"></a>
### cuvsGetLogLevel

Returns the current log level

```c
cuvsLogLevel_t cuvsGetLogLevel();
```

**Returns**

[`cuvsLogLevel_t`](/api-reference/c-api-core-c-api#cuvsloglevel-t)

<a id="cuvssetloglevel"></a>
### cuvsSetLogLevel

Sets the log level

```c
void cuvsSetLogLevel(cuvsLogLevel_t);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `arg1` |  | [`cuvsLogLevel_t`](/api-reference/c-api-core-c-api#cuvsloglevel-t) |  |

**Returns**

`void`

## cuVS Resources Handle

<a id="cuvsresources-t"></a>
### cuvsResources_t

An opaque C handle for C++ type `raft::resources`

```c
typedef uintptr_t cuvsResources_t;
```

<a id="cuvsresourcescreate"></a>
### cuvsResourcesCreate

Create an Initialized opaque C handle for C++ type `raft::resources`

```c
cuvsError_t cuvsResourcesCreate(cuvsResources_t* res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t*`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcescreatewithmemorytracking"></a>
### cuvsResourcesCreateWithMemoryTracking

Create an opaque C handle for C++ type `raft::resources` whose memory allocations are tracked and written as CSV samples from a background thread.

```c
cuvsError_t cuvsResourcesCreateWithMemoryTracking(cuvsResources_t* res,
const char* csv_path,
int64_t sample_interval_ms);
```

The returned handle wraps all reachable memory resources (host, pinned, managed, device, workspace, large_workspace) with allocation-tracking adaptors and replaces the global host and device memory resources for the lifetime of the handle. It can be used with single-GPU operations that accept a ::cuvsResources_t, except ::cuvsResourcesSetMemoryPool. The CSV reporter is stopped and the global memory resources are restored when the handle is destroyed via ::cuvsResourcesDestroy.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | out | [`cuvsResources_t*`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `csv_path` | in | `const char*` | Path to the output CSV file (created/truncated). Must be a non-empty, null-terminated UTF-8 string. |
| `sample_interval_ms` | in | `int64_t` | Minimum time in milliseconds between successive CSV samples. Pass 10 to match the C++ default. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcesdestroy"></a>
### cuvsResourcesDestroy

Destroy and de-allocate opaque C handle for C++ type `raft::resources`

```c
cuvsError_t cuvsResourcesDestroy(cuvsResources_t res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcessetmemorypool"></a>
### cuvsResourcesSetMemoryPool

Set a memory pool on the device used by these resources

```c
cuvsError_t cuvsResourcesSetMemoryPool(cuvsResources_t res,
int percent_of_free_memory);
```

Call before the handle's first operation that configures or uses a workspace or large workspace resource. RAFT captures the allocator when either resource is registered, so later device pool changes are rejected. Only handles created by ::cuvsResourcesCreate are supported. Passing a handle created by :cuvsResourcesCreateWithMemoryTracking returns CUVS_ERROR.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `percent_of_free_memory` | in | `int` | Percentage of free device memory to allocate for the pool |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcessetstreampool"></a>
### cuvsResourcesSetStreamPool

Set a CUDA stream pool on these resources

```c
cuvsError_t cuvsResourcesSetStreamPool(cuvsResources_t res, size_t num_streams);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `num_streams` | in | `size_t` | Number of non-blocking CUDA streams in the pool |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsstreamset"></a>
### cuvsStreamSet

Set cudaStream_t on cuvsResources_t to queue CUDA kernels on APIs that accept a cuvsResources_t handle

```c
cuvsError_t cuvsStreamSet(cuvsResources_t res, cudaStream_t stream);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `stream` | in | `cudaStream_t` | cudaStream_t stream to queue CUDA kernels |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsstreamget"></a>
### cuvsStreamGet

Get the cudaStream_t from a cuvsResources_t

```c
cuvsError_t cuvsStreamGet(cuvsResources_t res, cudaStream_t* stream);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `stream` | out | `cudaStream_t*` | cudaStream_t stream to queue CUDA kernels |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsstreamsync"></a>
### cuvsStreamSync

Syncs the current CUDA stream on the resources object

```c
cuvsError_t cuvsStreamSync(cuvsResources_t res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsdeviceidget"></a>
### cuvsDeviceIdGet

Get the id of the device associated with this cuvsResources_t

```c
cuvsError_t cuvsDeviceIdGet(cuvsResources_t res, int* device_id);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `device_id` | out | `int*` | int the id of the device associated with res |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcessetworkspacepool"></a>
### cuvsResourcesSetWorkspacePool

Configure the temporary workspace on this resources object as an uncapped pool, backed by the current device memory resource. After the initial reservation is allocated on first use, subsequent calls to cuvsRMMAlloc / cuvsRMMFree on the same resources handle hit the pool cache rather than calling cudaMallocAsync / cudaFreeAsync, reducing CUDA context lock contention under concurrent query threads. The pool grows without shrinking: freed allocations are returned to the pool rather than to the device, so the pool's high-water mark only increases until the resources object is destroyed.

```c
cuvsError_t cuvsResourcesSetWorkspacePool(cuvsResources_t res,
size_t initial_size_bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `initial_size_bytes` | in | `size_t` | initial pool reservation in bytes; size to cover the steady-state working set to avoid growth after warmup |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmultigpuresourcescreate"></a>
### cuvsMultiGpuResourcesCreate

Create an Initialized opaque C handle for C++ type `raft::device_resources_snmg` for multi-GPU operations

```c
cuvsError_t cuvsMultiGpuResourcesCreate(cuvsResources_t* res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t*`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmultigpuresourcescreatewithdeviceids"></a>
### cuvsMultiGpuResourcesCreateWithDeviceIds

Create an Initialized opaque C handle for C++ type `raft::device_resources_snmg` for multi-GPU operations with specific device IDs

```c
cuvsError_t cuvsMultiGpuResourcesCreateWithDeviceIds(cuvsResources_t* res,
DLManagedTensor* device_ids);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t*`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `device_ids` | in | `DLManagedTensor*` | DLManagedTensor* containing device IDs to use |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmultigpuresourcesdestroy"></a>
### cuvsMultiGpuResourcesDestroy

Destroy and de-allocate opaque C handle for C++ type `raft::device_resources_snmg`

```c
cuvsError_t cuvsMultiGpuResourcesDestroy(cuvsResources_t res);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmultigpuresourcessetmemorypool"></a>
### cuvsMultiGpuResourcesSetMemoryPool

Set a memory pool on all devices managed by the multi-GPU resources

```c
cuvsError_t cuvsMultiGpuResourcesSetMemoryPool(cuvsResources_t res, int percent_of_free_memory);
```

Call before the first operation that configures or uses a workspace or large workspace resource on the handle or any managed device. RAFT captures the allocator when either resource is registered, so later pool changes are rejected.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle for multi-GPU resources |
| `percent_of_free_memory` | in | `int` | Percent of free memory to allocate for the pool |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmultigpuresourcessetstreampool"></a>
### cuvsMultiGpuResourcesSetStreamPool

Set a CUDA stream pool on all devices managed by the multi-GPU resources

```c
cuvsError_t cuvsMultiGpuResourcesSetStreamPool(cuvsResources_t res,
size_t num_streams);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle for multi-GPU resources |
| `num_streams` | in | `size_t` | Number of CUDA streams in each device's pool |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

## cuVS Memory Allocation

<a id="cuvsrmmalloc"></a>
### cuvsRMMAlloc

Allocates device memory using RMM

```c
cuvsError_t cuvsRMMAlloc(cuvsResources_t res, void** ptr, size_t bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `ptr` | out | `void**` | Pointer to allocated device memory |
| `bytes` | in | `size_t` | Size in bytes to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrmmfree"></a>
### cuvsRMMFree

Deallocates device memory using RMM

```c
cuvsError_t cuvsRMMFree(cuvsResources_t res, void* ptr, size_t bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `ptr` | in | `void*` | Pointer to allocated device memory to free |
| `bytes` | in | `size_t` | Size in bytes to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrmmpoolmemoryresourceenable"></a>
### cuvsRMMPoolMemoryResourceEnable

Switches the working memory resource to use the RMM pool memory resource, which will bypass unnecessary synchronizations by allocating a chunk of device memory up front and carving that up for temporary memory allocations within algorithms. Be aware that this function will change the memory resource for the whole process and the new memory resource will be used until explicitly changed.

```c
cuvsError_t cuvsRMMPoolMemoryResourceEnable(int initial_pool_size_percent,
int max_pool_size_percent,
bool managed);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `initial_pool_size_percent` | in | `int` | The initial pool size as a percentage of the total available memory |
| `max_pool_size_percent` | in | `int` | The maximum pool size as a percentage of the total available memory |
| `managed` | in | `bool` | Whether to use a managed memory resource as upstream resource or not |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrmmasyncmemoryresourceenable"></a>
### cuvsRMMAsyncMemoryResourceEnable

Switches the working memory resource to use stream-ordered asynchronous allocation (cudaMallocAsync / cudaFreeAsync). Unlike the pool resource, this resource returns memory to the stream immediately without blocking the CPU, eliminating device-wide synchronization on deallocation. This is especially beneficial when multiple CAGRA searches run concurrently on separate CUDA streams, because the internal workspace allocations no longer serialize kernel launches. Be aware that this function will change the memory resource for the whole process and the new memory resource will be used until explicitly changed.

```c
cuvsError_t cuvsRMMAsyncMemoryResourceEnable();
```

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrmmmemoryresourcereset"></a>
### cuvsRMMMemoryResourceReset

Resets the memory resource to use the default memory resource (cuda_memory_resource)

```c
cuvsError_t cuvsRMMMemoryResourceReset();
```

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvspinnedmemorypool-t"></a>
### cuvsPinnedMemoryPool_t

An opaque handle for one pinned host memory pool.

```c
typedef uintptr_t cuvsPinnedMemoryPool_t;
```

<a id="cuvspinnedmemorypoolcreate"></a>
### cuvsPinnedMemoryPoolCreate

Creates a pinned host pool.

```c
cuvsError_t cuvsPinnedMemoryPoolCreate(cuvsPinnedMemoryPool_t* pool,
size_t initial_pool_size_bytes,
size_t max_pool_size_bytes);
```

initial_pool_size_bytes are reserved here. The pool grows on demand up to max_pool_size_bytes, which must be at least initial_pool_size_bytes. CUDA may round that maximum up to the pool's allocation chunk. An allocation that does not fit within the rounded maximum returns an error and does not fall back to cudaMallocHost. Destroy drops this handle. The pool is released when its last copy is gone; a cuvsResources_t that was given the pool holds its own copy.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `pool` | out | [`cuvsPinnedMemoryPool_t*`](/api-reference/c-api-core-c-api#cuvspinnedmemorypool-t) | The new pool handle |
| `initial_pool_size_bytes` | in | `size_t` | Bytes reserved at creation |
| `max_pool_size_bytes` | in | `size_t` | Requested maximum size, in bytes. CUDA may round it up. |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvspinnedmemorypooldestroy"></a>
### cuvsPinnedMemoryPoolDestroy

Drops a pool handle from cuvsPinnedMemoryPoolCreate.

```c
cuvsError_t cuvsPinnedMemoryPoolDestroy(cuvsPinnedMemoryPool_t pool);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `pool` | in | [`cuvsPinnedMemoryPool_t`](/api-reference/c-api-core-c-api#cuvspinnedmemorypool-t) | Pool handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvspinnedmemorypoolalloc"></a>
### cuvsPinnedMemoryPoolAlloc

Allocates pinned host memory from a pool.

```c
cuvsError_t cuvsPinnedMemoryPoolAlloc(cuvsPinnedMemoryPool_t pool,
void** ptr,
size_t bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `pool` | in | [`cuvsPinnedMemoryPool_t`](/api-reference/c-api-core-c-api#cuvspinnedmemorypool-t) | Pool handle |
| `ptr` | out | `void**` | Pointer to the allocated memory |
| `bytes` | in | `size_t` | Size in bytes to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvspinnedmemorypoolfree"></a>
### cuvsPinnedMemoryPoolFree

Returns memory to the pool it was allocated from.

```c
cuvsError_t cuvsPinnedMemoryPoolFree(cuvsPinnedMemoryPool_t pool,
void* ptr,
size_t bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `pool` | in | [`cuvsPinnedMemoryPool_t`](/api-reference/c-api-core-c-api#cuvspinnedmemorypool-t) | Pool handle that produced ptr |
| `ptr` | in | `void*` | Pointer from cuvsPinnedMemoryPoolAlloc on this pool |
| `bytes` | in | `size_t` | Size passed to cuvsPinnedMemoryPoolAlloc |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcessetpinnedmemorypool"></a>
### cuvsResourcesSetPinnedMemoryPool

Makes pinned allocations on this cuvsResources_t use the pool.

```c
cuvsError_t cuvsResourcesSetPinnedMemoryPool(cuvsResources_t res,
cuvsPinnedMemoryPool_t pool);
```

cuVS calls that take this resources, and cuvsResourcesPinnedAlloc, then draw from the pool and share its maximum. The caller's handle stays valid. cuvsRMMHostAlloc is unchanged. Not calling this leaves internal pinned allocations on one cudaMallocHost per call. Free outstanding cuvsResourcesPinnedAlloc pointers on this resources first. cuvsResourcesPinnedFree uses the allocator installed at free time, and cuVS internals do the same.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `pool` | in | [`cuvsPinnedMemoryPool_t`](/api-reference/c-api-core-c-api#cuvspinnedmemorypool-t) | Pool handle |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcespinnedalloc"></a>
### cuvsResourcesPinnedAlloc

Allocates pinned host memory through a cuvsResources_t.

```c
cuvsError_t cuvsResourcesPinnedAlloc(cuvsResources_t res, void** ptr, size_t bytes);
```

Uses the pool set by cuvsResourcesSetPinnedMemoryPool, or one cudaMallocHost per call if none was set.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `ptr` | out | `void**` | Pointer to the allocated memory |
| `bytes` | in | `size_t` | Size in bytes to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsresourcespinnedfree"></a>
### cuvsResourcesPinnedFree

Frees pinned host memory allocated by cuvsResourcesPinnedAlloc on this resources.

```c
cuvsError_t cuvsResourcesPinnedFree(cuvsResources_t res, void* ptr, size_t bytes);
```

Uses the pinned allocator installed on this resources at free time.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `ptr` | in | `void*` | Pointer from cuvsResourcesPinnedAlloc |
| `bytes` | in | `size_t` | Size passed to cuvsResourcesPinnedAlloc |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrmmhostalloc"></a>
### cuvsRMMHostAlloc

Allocates pinned memory on the host using RMM, one cudaHostAlloc per call.

```c
cuvsError_t cuvsRMMHostAlloc(void** ptr, size_t bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `ptr` | out | `void**` | Pointer to allocated host memory |
| `bytes` | in | `size_t` | Size in bytes to allocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsrmmhostfree"></a>
### cuvsRMMHostFree

Deallocates pinned memory on the host using RMM.

```c
cuvsError_t cuvsRMMHostFree(void* ptr, size_t bytes);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `ptr` | in | `void*` | Pointer to allocated host memory to free |
| `bytes` | in | `size_t` | Size in bytes to deallocate |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsversionget"></a>
### cuvsVersionGet

Get the version of the cuVS library

```c
cuvsError_t cuvsVersionGet(uint16_t* major, uint16_t* minor, uint16_t* patch);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `major` | out | `uint16_t*` | Major version |
| `minor` | out | `uint16_t*` | Minor version |
| `patch` | out | `uint16_t*` | Patch version |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmatrixcopy"></a>
### cuvsMatrixCopy

Copy a matrix

```c
cuvsError_t cuvsMatrixCopy(cuvsResources_t res, DLManagedTensor* src, DLManagedTensor* dst);
```

This function copies a matrix from dst to src. This lets you copy a matrix from device memory to host memory (or vice versa), while accounting for differences in strides.

Both src and dst must have the same shape and dtype, but can have different strides and device type. The memory for the output dst tensor must already be allocated and the tensor initialized.

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `src` | in | `DLManagedTensor*` | Pointer to DLManagedTensor to copy |
| `dst` | out | `DLManagedTensor*` | Pointer to DLManagedTensor to receive copy of data |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)

<a id="cuvsmatrixslicerows"></a>
### cuvsMatrixSliceRows

Slices rows from a matrix

```c
cuvsError_t cuvsMatrixSliceRows(
cuvsResources_t res, DLManagedTensor* src, int64_t start, int64_t end, DLManagedTensor* dst);
```

**Parameters**

| Name | Direction | Type | Description |
| --- | --- | --- | --- |
| `res` | in | [`cuvsResources_t`](/api-reference/c-api-core-c-api#cuvsresources-t) | cuvsResources_t opaque C handle |
| `src` | in | `DLManagedTensor*` | Pointer to DLManagedTensor to copy |
| `start` | in | `int64_t` | First row index to include in the output |
| `end` | in | `int64_t` | Last row index to include in the output |
| `dst` | out | `DLManagedTensor*` | Pointer to DLManagedTensor to receive slice from matrix |

**Returns**

[`cuvsError_t`](/api-reference/c-api-core-c-api#cuvserror-t)
