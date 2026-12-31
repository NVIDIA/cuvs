/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/neighbors/ivf_flat.h>
#include <cuvs/neighbors/range_search.h>

#include <stddef.h>
#include <string.h>

#define TRY(call)                                    \
  do {                                               \
    if ((call) != CUVS_SUCCESS) { goto cleanup; }    \
  } while (0)

static DLManagedTensor vector_tensor(
  void* data, int64_t* shape, DLDeviceType device, uint8_t code, uint8_t bits)
{
  DLManagedTensor t;
  memset(&t, 0, sizeof(t));
  t.dl_tensor.data               = data;
  t.dl_tensor.device.device_type = device;
  t.dl_tensor.ndim               = 1;
  t.dl_tensor.dtype.code         = code;
  t.dl_tensor.dtype.bits         = bits;
  t.dl_tensor.dtype.lanes        = 1;
  t.dl_tensor.shape              = shape;
  t.dl_tensor.strides            = NULL;
  return t;
}

/* Copies a device tensor to host memory of the same shape and dtype. */
static cuvsError_t to_host(cuvsResources_t res, DLManagedTensor* src, void* dst)
{
  DLManagedTensor h = *src;
  h.dl_tensor.data               = dst;
  h.dl_tensor.device.device_type = kDLCPU;
  h.manager_ctx                  = NULL;
  h.deleter                      = NULL;
  return cuvsMatrixCopy(res, src, &h);
}

/*
 * Builds an IVF-Flat index of `dataset` (device, float32 [n_rows, dim]) and range-searches the
 * device `queries` at one host radius, three ways:
 *   1. count only (no output slots): row offsets, statuses and total;
 *   2. caller-owned, with exactly the counted number of slots;
 *   3. owning (cuvsIvfFlatRangeSearchAlloc), read through the result's DLPack views.
 * Outputs are host arrays; the pair arrays must hold `max_pairs` elements.
 */
cuvsError_t run_ivf_flat_range(int64_t n_rows,
                               int64_t n_queries,
                               int64_t dim,
                               float* dataset,
                               float* queries,
                               cuvsDistanceType metric,
                               uint32_t n_lists,
                               float radius,
                               int64_t max_pairs,
                               int64_t* count_offsets,
                               uint8_t* count_status,
                               int64_t* count_total,
                               int64_t* offsets,
                               int64_t* indices,
                               float* distances,
                               uint8_t* status,
                               int64_t* total,
                               int64_t* owning_offsets,
                               int64_t* owning_indices,
                               float* owning_distances,
                               int64_t* owning_nnz)
{
  cuvsError_t err                      = CUVS_ERROR;
  cuvsResources_t res                  = 0;
  cuvsIvfFlatIndexParams_t build_p     = NULL;
  cuvsIvfFlatIndex_t index             = NULL;
  cuvsIvfFlatRangeSearchParams_t range = NULL;
  cuvsRangeResult_t result             = NULL;
  void *d_offsets = NULL, *d_nn = NULL, *d_status = NULL, *d_indices = NULL, *d_distances = NULL;
  int64_t n_pairs = 0;
  const int64_t zero = 0;

  if (cuvsResourcesCreate(&res) != CUVS_SUCCESS) { return CUVS_ERROR; }

  DLManagedTensor dataset_t;
  memset(&dataset_t, 0, sizeof(dataset_t));
  int64_t dataset_shape[2]             = {n_rows, dim};
  dataset_t.dl_tensor.data             = dataset;
  dataset_t.dl_tensor.device.device_type = kDLCUDA;
  dataset_t.dl_tensor.ndim             = 2;
  dataset_t.dl_tensor.dtype.code       = kDLFloat;
  dataset_t.dl_tensor.dtype.bits       = 32;
  dataset_t.dl_tensor.dtype.lanes      = 1;
  dataset_t.dl_tensor.shape            = dataset_shape;

  DLManagedTensor queries_t = dataset_t;
  int64_t queries_shape[2]  = {n_queries, dim};
  queries_t.dl_tensor.data  = queries;
  queries_t.dl_tensor.shape = queries_shape;

  TRY(cuvsIvfFlatIndexParamsCreate(&build_p));
  build_p->metric  = metric;
  build_p->n_lists = n_lists;
  TRY(cuvsIvfFlatIndexCreate(&index));
  TRY(cuvsIvfFlatBuild(res, build_p, &dataset_t, index));
  TRY(cuvsIvfFlatRangeSearchParamsCreate(&range));

  int64_t one = 1, n_offsets = n_queries + 1, n_q = n_queries, no_slots = 0;
  DLManagedTensor radius_t = vector_tensor(&radius, &one, kDLCPU, kDLFloat, 32);
  TRY(cuvsRMMAlloc(res, &d_offsets, sizeof(int64_t) * (size_t)n_offsets));
  TRY(cuvsRMMAlloc(res, &d_nn, sizeof(int64_t)));
  TRY(cuvsRMMAlloc(res, &d_status, (size_t)n_queries + 1));
  DLManagedTensor offsets_t = vector_tensor(d_offsets, &n_offsets, kDLCUDA, kDLInt, 64);
  DLManagedTensor nn_t      = vector_tensor(d_nn, &one, kDLCUDA, kDLInt, 64);
  DLManagedTensor status_t  = vector_tensor(d_status, &n_q, kDLCUDA, kDLUInt, 8);
  DLManagedTensor zero_t    = vector_tensor((void*)&zero, &one, kDLCPU, kDLInt, 64);
  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = (uintptr_t)NULL;

  /* 1. count only: no output slots */
  DLManagedTensor no_indices_t = vector_tensor(NULL, &no_slots, kDLCUDA, kDLInt, 64);
  TRY(cuvsMatrixCopy(res, &zero_t, &nn_t));
  TRY(cuvsIvfFlatRangeSearch(res,
                             range,
                             index,
                             &queries_t,
                             &radius_t,
                             NULL,
                             NULL,
                             &offsets_t,
                             &no_indices_t,
                             NULL,
                             &nn_t,
                             &status_t,
                             NULL,
                             filter));
  TRY(to_host(res, &offsets_t, count_offsets));
  TRY(to_host(res, &status_t, count_status));
  TRY(to_host(res, &nn_t, count_total));
  TRY(cuvsStreamSync(res));
  n_pairs = *count_total;
  if (n_pairs > max_pairs) { goto cleanup; }

  /* 2. caller-owned with exactly the counted space */
  TRY(cuvsRMMAlloc(res, &d_indices, sizeof(int64_t) * (size_t)(n_pairs + 1)));
  TRY(cuvsRMMAlloc(res, &d_distances, sizeof(float) * (size_t)(n_pairs + 1)));
  DLManagedTensor indices_t   = vector_tensor(d_indices, &n_pairs, kDLCUDA, kDLInt, 64);
  DLManagedTensor distances_t = vector_tensor(d_distances, &n_pairs, kDLCUDA, kDLFloat, 32);
  TRY(cuvsMatrixCopy(res, &zero_t, &nn_t));
  TRY(cuvsIvfFlatRangeSearch(res,
                             range,
                             index,
                             &queries_t,
                             &radius_t,
                             NULL,
                             NULL,
                             &offsets_t,
                             &indices_t,
                             &distances_t,
                             &nn_t,
                             &status_t,
                             NULL,
                             filter));
  TRY(to_host(res, &offsets_t, offsets));
  TRY(to_host(res, &indices_t, indices));
  TRY(to_host(res, &distances_t, distances));
  TRY(to_host(res, &status_t, status));
  TRY(to_host(res, &nn_t, total));

  /* 3. owning */
  TRY(cuvsRangeResultCreate(&result));
  TRY(cuvsIvfFlatRangeSearchAlloc(
    res, range, index, &queries_t, &radius_t, NULL, NULL, result, NULL, NULL, filter));
  TRY(cuvsRangeResultGetNnz(result, owning_nnz));
  if (*owning_nnz > max_pairs) { goto cleanup; }
  {
    DLManagedTensor v;
    memset(&v, 0, sizeof(v));
    TRY(cuvsRangeResultGetRowOffsets(result, &v));
    cuvsError_t e = to_host(res, &v, owning_offsets);
    v.deleter(&v);
    TRY(e);
    TRY(cuvsRangeResultGetIndices(result, &v));
    e = to_host(res, &v, owning_indices);
    v.deleter(&v);
    TRY(e);
    TRY(cuvsRangeResultGetDistances(result, &v));
    e = to_host(res, &v, owning_distances);
    v.deleter(&v);
    TRY(e);
  }
  TRY(cuvsStreamSync(res));
  err = CUVS_SUCCESS;

cleanup:
  if (result != NULL) { cuvsRangeResultDestroy(result); }
  if (d_distances != NULL) { cuvsRMMFree(res, d_distances, sizeof(float) * (size_t)(n_pairs + 1)); }
  if (d_indices != NULL) { cuvsRMMFree(res, d_indices, sizeof(int64_t) * (size_t)(n_pairs + 1)); }
  if (d_status != NULL) { cuvsRMMFree(res, d_status, (size_t)n_queries + 1); }
  if (d_nn != NULL) { cuvsRMMFree(res, d_nn, sizeof(int64_t)); }
  if (d_offsets != NULL) { cuvsRMMFree(res, d_offsets, sizeof(int64_t) * (size_t)(n_queries + 1)); }
  if (range != NULL) { cuvsIvfFlatRangeSearchParamsDestroy(range); }
  if (index != NULL) { cuvsIvfFlatIndexDestroy(index); }
  if (build_p != NULL) { cuvsIvfFlatIndexParamsDestroy(build_p); }
  cuvsResourcesDestroy(res);
  return err;
}
