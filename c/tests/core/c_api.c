/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/c_api.h>
#include <cuvs/version_config.h>

#include <stdio.h>
#include <stdlib.h>

int main()
{
  // Create resources
  cuvsResources_t res;
  cuvsError_t create_error = cuvsResourcesCreate(&res);
  if (create_error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Set CUDA stream
  cudaStream_t stream;
  cudaStreamCreate(&stream);
  cuvsError_t stream_error = cuvsStreamSet(res, stream);
  if (stream_error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Allocate memory
  void* ptr;
  size_t bytes      = 1024;
  cuvsError_t error = cuvsRMMAlloc(res, &ptr, bytes);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Free memory
  error = cuvsRMMFree(res, ptr, bytes);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Enable pool memory resource
  error = cuvsRMMPoolMemoryResourceEnable(10, 100, false);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Allocate memory again
  error = cuvsRMMAlloc(res, &ptr, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Free memory
  error = cuvsRMMFree(res, ptr, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Reset pool memory resource
  error = cuvsRMMMemoryResourceReset();
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Enable pool memory resource (managed)
  error = cuvsRMMPoolMemoryResourceEnable(10, 100, true);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Allocate memory again
  error = cuvsRMMAlloc(res, &ptr, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Free memory
  error = cuvsRMMFree(res, ptr, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Reset pool memory resource
  error = cuvsRMMMemoryResourceReset();
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Enable async memory resource
  error = cuvsRMMAsyncMemoryResourceEnable();
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Allocate memory again
  error = cuvsRMMAlloc(res, &ptr, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Free memory
  error = cuvsRMMFree(res, ptr, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Reset async memory resource
  error = cuvsRMMMemoryResourceReset();
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Alloc memory on host (pinned)
  void* ptr3;
  cuvsError_t alloc_error_pinned = cuvsRMMHostAlloc(&ptr3, 1024);
  if (alloc_error_pinned == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Free memory
  cuvsError_t free_error_pinned = cuvsRMMHostFree(ptr3, 1024);
  if (free_error_pinned == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Enabling the pool fails while an unpooled allocation is outstanding
  error = cuvsRMMHostAlloc(&ptr3, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }
  error = cuvsRMMPinnedHostPoolEnable(2048, 4096);
  if (error != CUVS_ERROR) { exit(EXIT_FAILURE); }
  // Disabling with no pool enabled does nothing, even with an allocation outstanding
  error = cuvsRMMPinnedHostPoolDisable();
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }
  error = cuvsRMMHostFree(ptr3, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Freeing with nothing outstanding fails instead of underflowing the count
  error = cuvsRMMHostFree(ptr3, 1024);
  if (error != CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Pinned host pool: allocations come from the pool
  error = cuvsRMMPinnedHostPoolEnable(2048, 4096);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  void* ptr4;
  error = cuvsRMMHostAlloc(&ptr4, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Does not fit in the initial 2048 bytes, so the pool grows (still within the maximum)
  void* ptr5;
  error = cuvsRMMHostAlloc(&ptr5, 2048);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // A request beyond the maximum fails instead of falling back to unpooled memory
  void* ptr6;
  error = cuvsRMMHostAlloc(&ptr6, 8192);
  if (error != CUVS_ERROR) { exit(EXIT_FAILURE); }

  error = cuvsRMMHostFree(ptr5, 2048);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Disabling fails while ptr4 is outstanding (the failed 8192-byte request is not counted)
  error = cuvsRMMPinnedHostPoolDisable();
  if (error != CUVS_ERROR) { exit(EXIT_FAILURE); }

  error = cuvsRMMHostFree(ptr4, 1024);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // With nothing outstanding, enabling again replaces the pool
  error = cuvsRMMPinnedHostPoolEnable(2048, 4096);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  error = cuvsRMMPinnedHostPoolDisable();
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Destroy resources
  error = cuvsResourcesDestroy(res);
  if (error == CUVS_ERROR) { exit(EXIT_FAILURE); }

  // Check version
  uint16_t major, minor, patch;
  error = cuvsVersionGet(&major, &minor, &patch);
  if (error == CUVS_ERROR || major != CUVS_VERSION_MAJOR || minor != CUVS_VERSION_MINOR ||
      patch != CUVS_VERSION_PATCH) {
    exit(EXIT_FAILURE);
  }

  return 0;
}
