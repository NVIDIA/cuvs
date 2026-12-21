/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/neighbors/ivf_rabitq_bitplane.h>
#include <cuvs/neighbors/range_search.h>

#include <stddef.h>
#include <string.h>

#define TRY(call)                                 \
  do {                                            \
    if ((call) != CUVS_SUCCESS) { goto cleanup; } \
  } while (0)

/* A non-owning, row-major DLPack tensor over `data`. */
static DLManagedTensor tensor(
  void* data, int ndim, int64_t* shape, DLDeviceType device, uint8_t code, uint8_t bits)
{
  DLManagedTensor t;
  memset(&t, 0, sizeof(t));
  t.dl_tensor.data               = data;
  t.dl_tensor.device.device_type = device;
  t.dl_tensor.ndim               = ndim;
  t.dl_tensor.dtype.code         = code;
  t.dl_tensor.dtype.bits         = bits;
  t.dl_tensor.dtype.lanes        = 1;
  t.dl_tensor.shape              = shape;
  t.dl_tensor.strides            = NULL;
  return t;
}

/* Copies a device tensor to host memory of the same shape and dtype (stream-ordered). */
static cuvsError_t to_host(cuvsResources_t res, DLManagedTensor* src, void* dst)
{
  DLManagedTensor h              = *src;
  h.dl_tensor.data               = dst;
  h.dl_tensor.device.device_type = kDLCPU;
  h.manager_ctx                  = NULL;
  h.deleter                      = NULL;
  return cuvsMatrixCopy(res, src, &h);
}

/*
 * Copies the three arrays of an owning result to host arrays of at least `max_pairs` pairs and
 * synchronizes; CUVS_ERROR if the result holds more pairs.
 */
static cuvsError_t result_to_host(cuvsResources_t res,
                                  cuvsRangeResult_t result,
                                  int64_t max_pairs,
                                  int64_t* offsets,
                                  int64_t* indices,
                                  float* distances,
                                  int64_t* nnz)
{
  DLManagedTensor v;
  cuvsError_t e = cuvsRangeResultGetNnz(result, nnz);
  if (e != CUVS_SUCCESS || *nnz > max_pairs) { return CUVS_ERROR; }
  memset(&v, 0, sizeof(v));
  if (cuvsRangeResultGetRowOffsets(result, &v) != CUVS_SUCCESS) { return CUVS_ERROR; }
  e = to_host(res, &v, offsets);
  v.deleter(&v);
  if (e != CUVS_SUCCESS) { return e; }
  if (cuvsRangeResultGetIndices(result, &v) != CUVS_SUCCESS) { return CUVS_ERROR; }
  e = to_host(res, &v, indices);
  v.deleter(&v);
  if (e != CUVS_SUCCESS) { return e; }
  if (cuvsRangeResultGetDistances(result, &v) != CUVS_SUCCESS) { return CUVS_ERROR; }
  e = to_host(res, &v, distances);
  v.deleter(&v);
  if (e != CUVS_SUCCESS) { return e; }
  return cuvsStreamSync(res);
}

/*
 * Builds a bit-plane IVF-RaBitQ index of `dataset` (device, float32 [n_rows, dim]) and
 * range-searches the device `queries` at one host radius, three ways:
 *   1. count only (no output slots): row offsets, statuses and total;
 *   2. caller-owned, with exactly the counted number of slots;
 *   3. owning (cuvsIvfRabitqBitplaneRangeSearchAlloc), read through the result's DLPack views.
 * Outputs are host arrays; the pair arrays must hold `max_pairs` elements (CUVS_ERROR if the count
 * exceeds it).
 */
cuvsError_t run_ivf_rabitq_bitplane_range(int64_t n_rows,
                                          int64_t n_queries,
                                          int64_t dim,
                                          float* dataset,
                                          float* queries,
                                          cuvsDistanceType metric,
                                          uint32_t n_lists,
                                          bool exact,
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
  cuvsError_t err                                = CUVS_ERROR;
  cuvsResources_t res                            = 0;
  cuvsIvfRabitqBitplaneIndexParams_t build_p     = NULL;
  cuvsIvfRabitqBitplaneIndex_t index             = NULL;
  cuvsIvfRabitqBitplaneRangeSearchParams_t range = NULL;
  cuvsRangeResult_t result                       = NULL;
  void *d_offsets = NULL, *d_nn = NULL, *d_status = NULL, *d_indices = NULL, *d_distances = NULL;
  int64_t n_pairs    = 0;
  const int64_t zero = 0;
  bool has_rows      = false;

  if (cuvsResourcesCreate(&res) != CUVS_SUCCESS) { return CUVS_ERROR; }

  int64_t dataset_shape[2]  = {n_rows, dim};
  int64_t queries_shape[2]  = {n_queries, dim};
  DLManagedTensor dataset_t = tensor(dataset, 2, dataset_shape, kDLCUDA, kDLFloat, 32);
  DLManagedTensor queries_t = tensor(queries, 2, queries_shape, kDLCUDA, kDLFloat, 32);

  TRY(cuvsIvfRabitqBitplaneIndexParamsCreate(&build_p));
  build_p->metric  = metric;
  build_p->n_lists = n_lists;
  TRY(cuvsIvfRabitqBitplaneIndexCreate(&index));
  TRY(cuvsIvfRabitqBitplaneBuild(res, build_p, &dataset_t, index));
  TRY(cuvsIvfRabitqBitplaneIndexHasRows(index, &has_rows));
  if (!has_rows) { goto cleanup; } /* a device build attaches its dataset */
  TRY(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&range));
  range->exact = exact;

  int64_t one = 1, n_offsets = n_queries + 1, n_q = n_queries, no_slots = 0;
  DLManagedTensor radius_t = tensor(&radius, 1, &one, kDLCPU, kDLFloat, 32);
  TRY(cuvsRMMAlloc(res, &d_offsets, sizeof(int64_t) * (size_t)n_offsets));
  TRY(cuvsRMMAlloc(res, &d_nn, sizeof(int64_t)));
  TRY(cuvsRMMAlloc(res, &d_status, (size_t)n_queries + 1));
  DLManagedTensor offsets_t = tensor(d_offsets, 1, &n_offsets, kDLCUDA, kDLInt, 64);
  DLManagedTensor nn_t      = tensor(d_nn, 1, &one, kDLCUDA, kDLInt, 64);
  DLManagedTensor status_t  = tensor(d_status, 1, &n_q, kDLCUDA, kDLUInt, 8);
  DLManagedTensor zero_t    = tensor((void*)&zero, 1, &one, kDLCPU, kDLInt, 64);
  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = (uintptr_t)NULL;

  /* 1. count only: no output slots */
  DLManagedTensor no_indices_t = tensor(NULL, 1, &no_slots, kDLCUDA, kDLInt, 64);
  TRY(cuvsMatrixCopy(res, &zero_t, &nn_t));
  TRY(cuvsIvfRabitqBitplaneRangeSearch(res,
                                       range,
                                       index,
                                       &queries_t,
                                       &radius_t,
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
  DLManagedTensor indices_t   = tensor(d_indices, 1, &n_pairs, kDLCUDA, kDLInt, 64);
  DLManagedTensor distances_t = tensor(d_distances, 1, &n_pairs, kDLCUDA, kDLFloat, 32);
  TRY(cuvsMatrixCopy(res, &zero_t, &nn_t));
  TRY(cuvsIvfRabitqBitplaneRangeSearch(res,
                                       range,
                                       index,
                                       &queries_t,
                                       &radius_t,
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
  TRY(cuvsIvfRabitqBitplaneRangeSearchAlloc(
    res, range, index, &queries_t, &radius_t, NULL, result, NULL, NULL, filter));
  TRY(result_to_host(
    res, result, max_pairs, owning_offsets, owning_indices, owning_distances, owning_nnz));
  err = CUVS_SUCCESS;

cleanup:
  if (result != NULL) { cuvsRangeResultDestroy(result); }
  if (d_distances != NULL) { cuvsRMMFree(res, d_distances, sizeof(float) * (size_t)(n_pairs + 1)); }
  if (d_indices != NULL) { cuvsRMMFree(res, d_indices, sizeof(int64_t) * (size_t)(n_pairs + 1)); }
  if (d_status != NULL) { cuvsRMMFree(res, d_status, (size_t)n_queries + 1); }
  if (d_nn != NULL) { cuvsRMMFree(res, d_nn, sizeof(int64_t)); }
  if (d_offsets != NULL) { cuvsRMMFree(res, d_offsets, sizeof(int64_t) * (size_t)(n_queries + 1)); }
  if (range != NULL) { cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(range); }
  if (index != NULL) { cuvsIvfRabitqBitplaneIndexDestroy(index); }
  if (build_p != NULL) { cuvsIvfRabitqBitplaneIndexParamsDestroy(build_p); }
  cuvsResourcesDestroy(res);
  return err;
}

/*
 * Builds a bit-plane index of a host dataset (float32 [n_rows, dim]) with 2 + 4 bit levels (the
 * build also writes the rows in the index's order to `ordered_file`, unless it is NULL), saves it
 * to `index_file` (and its refine level to `level_file`, unless it is NULL) and loads it back with
 * the id map in pinned host memory and level 1 in pinned host memory (or read from `level_file` as
 * `io_mode` says), attaches the rows from `row_file` (raw float32 rows from byte `row_offset` on,
 * in the order `order`, read as `io_mode` says) and runs an exact owning range search of the
 * device `queries` at one host radius. `has_rows` receives whether rows were attached after the
 * host build, after the load and after attaching the file; `device_levels` the loaded index's
 * device levels.
 */
cuvsError_t run_ivf_rabitq_bitplane_file_rows(int64_t n_rows,
                                              int64_t n_queries,
                                              int64_t dim,
                                              float* host_dataset,
                                              float* queries,
                                              cuvsDistanceType metric,
                                              uint32_t n_lists,
                                              const char* index_file,
                                              const char* ordered_file,
                                              const char* level_file,
                                              const char* row_file,
                                              uint64_t row_offset,
                                              enum cuvsIvfRabitqBitplaneIoMode io_mode,
                                              enum cuvsIvfRabitqBitplaneRowOrder order,
                                              float radius,
                                              int64_t max_pairs,
                                              bool* has_rows,
                                              uint32_t* device_levels,
                                              int64_t* offsets,
                                              int64_t* indices,
                                              float* distances,
                                              int64_t* nnz)
{
  cuvsError_t err                                = CUVS_ERROR;
  cuvsResources_t res                            = 0;
  cuvsIvfRabitqBitplaneIndexParams_t build_p     = NULL;
  cuvsIvfRabitqBitplaneIndex_t built             = NULL;
  cuvsIvfRabitqBitplaneIndex_t loaded            = NULL;
  cuvsIvfRabitqBitplaneRangeSearchParams_t range = NULL;
  cuvsRangeResult_t result                       = NULL;
  const uint32_t one_device_level                = 1;
  const enum cuvsIvfRabitqBitplanePlacement host = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST;
  /* the refine level read from the level file in the rows' io mode; with pinned rows, kept in
     pinned host memory (host_levels 1: a level file is read buffered or direct) */
  struct cuvsIvfRabitqBitplaneLevelFile levels;
  levels.path = level_file;
  levels.io_mode =
    io_mode == CUVS_IVF_RABITQ_BITPLANE_IO_PINNED ? CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED : io_mode;
  levels.io_threads  = 0;
  levels.host_levels = io_mode == CUVS_IVF_RABITQ_BITPLANE_IO_PINNED ? 1 : 0;
  enum cuvsIvfRabitqBitplanePlacement id_map = CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE;

  if (cuvsResourcesCreate(&res) != CUVS_SUCCESS) { return CUVS_ERROR; }

  int64_t dataset_shape[2]  = {n_rows, dim};
  int64_t queries_shape[2]  = {n_queries, dim};
  int64_t one               = 1;
  DLManagedTensor dataset_t = tensor(host_dataset, 2, dataset_shape, kDLCPU, kDLFloat, 32);
  DLManagedTensor queries_t = tensor(queries, 2, queries_shape, kDLCUDA, kDLFloat, 32);
  DLManagedTensor radius_t  = tensor(&radius, 1, &one, kDLCPU, kDLFloat, 32);
  cuvsFilter filter;
  filter.type = NO_FILTER;
  filter.addr = (uintptr_t)NULL;

  TRY(cuvsIvfRabitqBitplaneIndexParamsCreate(&build_p));
  build_p->metric        = metric;
  build_p->n_lists       = n_lists;
  build_p->bits_per_dim  = 6;
  build_p->n_levels      = 2;
  build_p->level_bits[0] = 2;
  build_p->level_bits[1] = 4;
  build_p->row_file_path = ordered_file;
  TRY(cuvsIvfRabitqBitplaneIndexCreate(&built));
  TRY(cuvsIvfRabitqBitplaneBuild(res, build_p, &dataset_t, built));
  TRY(cuvsIvfRabitqBitplaneIndexHasRows(built, &has_rows[0]));
  TRY(cuvsIvfRabitqBitplaneSerialize(res, index_file, built));
  if (level_file != NULL) { TRY(cuvsIvfRabitqBitplaneWriteLevelFile(res, built, level_file)); }

  TRY(cuvsIvfRabitqBitplaneIndexCreate(&loaded));
  TRY(cuvsIvfRabitqBitplaneDeserializeWithPlacement(
    res, index_file, &one_device_level, &host, level_file != NULL ? &levels : NULL, loaded));
  TRY(cuvsIvfRabitqBitplaneIndexHasRows(loaded, &has_rows[1]));
  TRY(cuvsIvfRabitqBitplaneIndexGetPlacement(loaded, device_levels, NULL, &id_map));
  if (id_map != CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST) { goto cleanup; }
  TRY(
    cuvsIvfRabitqBitplaneUpdateRowsFromFile(res, loaded, row_file, row_offset, io_mode, order, 0));
  TRY(cuvsIvfRabitqBitplaneIndexHasRows(loaded, &has_rows[2]));

  TRY(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&range));
  range->exact = true;
  TRY(cuvsRangeResultCreate(&result));
  TRY(cuvsIvfRabitqBitplaneRangeSearchAlloc(
    res, range, loaded, &queries_t, &radius_t, NULL, result, NULL, NULL, filter));
  TRY(result_to_host(res, result, max_pairs, offsets, indices, distances, nnz));
  err = CUVS_SUCCESS;

cleanup:
  if (result != NULL) { cuvsRangeResultDestroy(result); }
  if (range != NULL) { cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(range); }
  if (loaded != NULL) { cuvsIvfRabitqBitplaneIndexDestroy(loaded); }
  if (built != NULL) { cuvsIvfRabitqBitplaneIndexDestroy(built); }
  if (build_p != NULL) { cuvsIvfRabitqBitplaneIndexParamsDestroy(build_p); }
  cuvsResourcesDestroy(res);
  return err;
}
