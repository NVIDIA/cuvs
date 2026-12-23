/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/c_api.h>
#include <cuvs/version_config.h>

#include <stdio.h>
#include <stdlib.h>

static void fail(const char* step)
{
  const char* msg = cuvsGetLastErrorText();
  fprintf(stderr,
          "c_api_test failed at %s: %s\n",
          step,
          (msg != NULL && msg[0] != '\0') ? msg : "(no error text)");
  exit(EXIT_FAILURE);
}

int main()
{
  // Create resources
  cuvsResources_t res;
  cuvsError_t create_error = cuvsResourcesCreate(&res);
  if (create_error == CUVS_ERROR) { fail("cuvsResourcesCreate"); }

  // Set CUDA stream
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cuvsError_t stream_error = cuvsStreamSet(res, stream);
  if (stream_error == CUVS_ERROR) { fail("cuvsStreamSet"); }

  // Allocate memory
  void* ptr;
  size_t bytes      = 1024;
  cuvsError_t error = cuvsRMMAlloc(res, &ptr, bytes);
  if (error == CUVS_ERROR) { fail("cuvsRMMAlloc"); }

  // Free memory
  error = cuvsRMMFree(res, ptr, bytes);
  if (error == CUVS_ERROR) { fail("cuvsRMMFree"); }

  // Enable pool memory resource
  error = cuvsRMMPoolMemoryResourceEnable(10, 100, false);
  if (error == CUVS_ERROR) { fail("cuvsRMMPoolMemoryResourceEnable"); }

  // Allocate memory again
  error = cuvsRMMAlloc(res, &ptr, 1024);
  if (error == CUVS_ERROR) { fail("cuvsRMMAlloc after pool enable"); }

  // Free memory
  error = cuvsRMMFree(res, ptr, 1024);
  if (error == CUVS_ERROR) { fail("cuvsRMMFree after pool enable"); }

  // Reset pool memory resource
  error = cuvsRMMMemoryResourceReset();
  if (error == CUVS_ERROR) { fail("cuvsRMMMemoryResourceReset"); }

  // Enable pool memory resource (managed)
  error = cuvsRMMPoolMemoryResourceEnable(10, 100, true);
  if (error == CUVS_ERROR) { fail("cuvsRMMPoolMemoryResourceEnable managed"); }

  // Allocate memory again
  error = cuvsRMMAlloc(res, &ptr, 1024);
  if (error == CUVS_ERROR) { fail("cuvsRMMAlloc managed pool"); }

  // Free memory
  error = cuvsRMMFree(res, ptr, 1024);
  if (error == CUVS_ERROR) { fail("cuvsRMMFree managed pool"); }

  // Reset pool memory resource
  error = cuvsRMMMemoryResourceReset();
  if (error == CUVS_ERROR) { fail("cuvsRMMMemoryResourceReset managed"); }

  // Enable async memory resource
  error = cuvsRMMAsyncMemoryResourceEnable();
  if (error == CUVS_ERROR) { fail("cuvsRMMAsyncMemoryResourceEnable"); }

  // Allocate memory again
  error = cuvsRMMAlloc(res, &ptr, 1024);
  if (error == CUVS_ERROR) { fail("cuvsRMMAlloc async"); }

  // Free memory
  error = cuvsRMMFree(res, ptr, 1024);
  if (error == CUVS_ERROR) { fail("cuvsRMMFree async"); }

  // Reset async memory resource
  error = cuvsRMMMemoryResourceReset();
  if (error == CUVS_ERROR) { fail("cuvsRMMMemoryResourceReset async"); }

  // Alloc memory on host (pinned)
  void* ptr3;
  cuvsError_t alloc_error_pinned = cuvsRMMHostAlloc(&ptr3, 1024);
  if (alloc_error_pinned == CUVS_ERROR) { fail("cuvsRMMHostAlloc"); }

  // Free memory
  cuvsError_t free_error_pinned = cuvsRMMHostFree(ptr3, 1024);
  if (free_error_pinned == CUVS_ERROR) { fail("cuvsRMMHostFree"); }

  // max smaller than initial is rejected before anything is pinned
  cuvsPinnedMemoryPool_t pool;
  error = cuvsPinnedMemoryPoolCreate(&pool, 4096, 2048);
  if (error != CUVS_ERROR) { fail("cuvsPinnedMemoryPoolCreate max < initial was accepted"); }

  // The driver rounds maxSize up to its chunk size. 4 MiB was raised far
  // enough that an 8 MiB request still succeeded. 128 MiB is on a chunk
  // boundary; 256 MiB is past that ceiling.
  const size_t initial = 64u << 20;
  const size_t maximum = 128u << 20;
  const size_t small   = 32u << 20;
  const size_t grow    = 64u << 20;
  const size_t over    = 256u << 20;

  // Pinned host pool: allocations come from this handle, not from cuvsRMMHostAlloc
  error = cuvsPinnedMemoryPoolCreate(&pool, initial, maximum);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolCreate"); }

  void* ptr4;
  error = cuvsPinnedMemoryPoolAlloc(pool, &ptr4, small);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolAlloc small"); }

  // 32 MiB + 64 MiB is 96 MiB: past the initial 64 MiB, still within the 128 MiB maximum
  void* ptr5;
  error = cuvsPinnedMemoryPoolAlloc(pool, &ptr5, grow);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolAlloc grow"); }

  // A request beyond the maximum fails instead of falling back to cudaMallocHost
  void* ptr6;
  error = cuvsPinnedMemoryPoolAlloc(pool, &ptr6, over);
  if (error != CUVS_ERROR) { fail("cuvsPinnedMemoryPoolAlloc over max was accepted"); }

  error = cuvsPinnedMemoryPoolFree(pool, ptr5, grow);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolFree grow"); }

  // Freed bytes can be allocated again
  error = cuvsPinnedMemoryPoolAlloc(pool, &ptr5, grow);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolAlloc reuse"); }
  error = cuvsPinnedMemoryPoolFree(pool, ptr5, grow);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolFree reuse"); }

  // cuvsRMMHostAlloc does not draw from the pool, so a request past the maximum still succeeds
  error = cuvsRMMHostAlloc(&ptr3, over);
  if (error == CUVS_ERROR) { fail("cuvsRMMHostAlloc over pool max"); }
  error = cuvsRMMHostFree(ptr3, over);
  if (error == CUVS_ERROR) { fail("cuvsRMMHostFree over pool max"); }

  error = cuvsPinnedMemoryPoolFree(pool, ptr4, small);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolFree small"); }

  // Attaching makes this resources share the same pool
  error = cuvsResourcesSetPinnedMemoryPool(res, pool);
  if (error == CUVS_ERROR) { fail("cuvsResourcesSetPinnedMemoryPool"); }

  void* ptr7;
  error = cuvsResourcesPinnedAlloc(res, &ptr7, small);
  if (error == CUVS_ERROR) { fail("cuvsResourcesPinnedAlloc"); }
  error = cuvsResourcesPinnedFree(res, ptr7, small);
  if (error == CUVS_ERROR) { fail("cuvsResourcesPinnedFree"); }

  error = cuvsResourcesPinnedAlloc(res, &ptr7, over);
  if (error != CUVS_ERROR) { fail("cuvsResourcesPinnedAlloc over max was accepted"); }

  // Dropping the caller's handle leaves the copy held by resources
  error = cuvsPinnedMemoryPoolDestroy(pool);
  if (error == CUVS_ERROR) { fail("cuvsPinnedMemoryPoolDestroy"); }
  error = cuvsResourcesPinnedAlloc(res, &ptr7, small);
  if (error == CUVS_ERROR) { fail("cuvsResourcesPinnedAlloc after destroy"); }
  error = cuvsResourcesPinnedFree(res, ptr7, small);
  if (error == CUVS_ERROR) { fail("cuvsResourcesPinnedFree after destroy"); }

  // Destroy resources
  error = cuvsResourcesDestroy(res);
  if (error == CUVS_ERROR) { fail("cuvsResourcesDestroy"); }

  // Check version
  uint16_t major, minor, patch;
  error = cuvsVersionGet(&major, &minor, &patch);
  if (error == CUVS_ERROR || major != CUVS_VERSION_MAJOR || minor != CUVS_VERSION_MINOR ||
      patch != CUVS_VERSION_PATCH) {
    fail("cuvsVersionGet");
  }

  return 0;
}
