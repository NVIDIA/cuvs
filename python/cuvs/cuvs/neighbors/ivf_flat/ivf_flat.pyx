#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cython: language_level=3

import numpy as np

cimport cuvs.common.cydlpack

from cuvs.common.resources import auto_sync_resources

from cython.operator cimport dereference as deref
from libcpp cimport bool, cast
from libcpp.string cimport string

from cuvs.common cimport cydlpack
from cuvs.common.c_api cimport cuvsMatrixCopy, cuvsStreamSync
from cuvs.distance_type cimport cuvsDistanceType
from cuvs.neighbors.range_calibration.range_calibration cimport (
    CUVS_RANGE_PROBE_RULE_AUTO,
    CUVS_RANGE_PROBE_RULE_CAP,
    CUVS_RANGE_PROBE_RULE_GAP,
    RangeCalibration,
    cuvsRangeCalibrationParams_t,
    cuvsRangeCalibrationParamsCreate,
    cuvsRangeCalibrationParamsDestroy,
    cuvsRangeProbeRule,
    cuvsRangeResult_t,
    cuvsRangeResultCreate,
    cuvsRangeResultDestroy,
    cuvsRangeResultGetDistances,
    cuvsRangeResultGetIndices,
    cuvsRangeResultGetNnz,
    cuvsRangeResultGetRowOffsets,
)

from pylibraft.common import auto_convert_output, cai_wrapper, device_ndarray
from pylibraft.common.cai_wrapper import wrap_array
from pylibraft.common.interruptible import cuda_interruptible

from cuvs.common.device_tensor_view import DeviceTensorView
from cuvs.distance import DISTANCE_NAMES, DISTANCE_TYPES
from cuvs.neighbors.common import _check_input_array
from cuvs.neighbors.filters import no_filter
from cuvs.neighbors.range_calibration import compute_probe_margins

from libc.stdint cimport (
    int8_t,
    int64_t,
    uint8_t,
    uint32_t,
    uint64_t,
    uintptr_t,
)

from cuvs.common.exceptions import check_cuvs


cdef class IndexParams:
    """
    Parameters to build index for IvfFlat nearest neighbor search

    Parameters
    ----------
    n_lists : int, default = 1024
        The number of clusters used in the coarse quantizer.
    metric : str, default = "sqeuclidean"
        String denoting the metric type.
        Valid values for metric: ["sqeuclidean", "inner_product",
        "euclidean", "cosine"], where

            - sqeuclidean is the euclidean distance without the square root
              operation, i.e.: distance(a,b) = \\sum_i (a_i - b_i)^2,
            - euclidean is the euclidean distance
            - inner product distance is defined as
              distance(a, b) = \\sum_i a_i * b_i.
            - cosine distance is defined as
              distance(a, b) = 1 - \\sum_i a_i * b_i / ( ||a||_2 * ||b||_2).

    kmeans_n_iters : int, default = 20
        The number of iterations searching for kmeans centers during index
        building.
        The default setting is often fine, but this parameter can be decreased
        to improve training time wih larger trainset fractions (10M+ vectors)
        or increased for smaller trainset fractions (very small number of
        vectors) to improve recall.
    kmeans_trainset_fraction : int, default = 0.5
        If kmeans_trainset_fraction is less than 1, then the dataset is
        subsampled, and only n_samples * kmeans_trainset_fraction rows
        are used for training.
    add_data_on_build : bool, default = True
        After training the coarse and fine quantizers, we will populate
        the index with the dataset if add_data_on_build == True, otherwise
        the index is left empty, and the extend method can be used
        to add new vectors to the index.
    adaptive_centers : bool, default = False
        By default (adaptive_centers = False), the cluster centers are
        trained in `ivf_flat.build`, and and never modified in
        `ivf_flat.extend`. The alternative behavior (adaptive_centers
        = true) is to update the cluster centers for new data when it is
        added. In this case, `index.centers()` are always exactly the
        centroids of the data in the corresponding clusters. The drawback
        of this behavior is that the centroids depend on the order of
        adding new data (through the classification of the added data);
        that is, `index.centers()` "drift" together with the changing
        distribution of the newly added data.
    """

    def __cinit__(self):
        cuvsIvfFlatIndexParamsCreate(&self.params)

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsIvfFlatIndexParamsDestroy(self.params))

    def __init__(self, *,
                 n_lists=1024,
                 metric="sqeuclidean",
                 metric_arg=2.0,
                 kmeans_n_iters=20,
                 kmeans_trainset_fraction=0.5,
                 adaptive_centers=False,
                 add_data_on_build=True,
                 conservative_memory_allocation=False):
        self.params.metric = <cuvsDistanceType>DISTANCE_TYPES[metric]
        self.params.metric_arg = metric_arg
        self.params.add_data_on_build = add_data_on_build
        self.params.n_lists = n_lists
        self.params.kmeans_n_iters = kmeans_n_iters
        self.params.kmeans_trainset_fraction = kmeans_trainset_fraction
        self.params.adaptive_centers = adaptive_centers
        self.params.conservative_memory_allocation = \
            conservative_memory_allocation

    def get_handle(self):
        return <size_t> self.params

    @property
    def metric(self):
        return DISTANCE_NAMES[self.params.metric]

    @property
    def metric_arg(self):
        return self.params.metric_arg

    @property
    def add_data_on_build(self):
        return self.params.add_data_on_build

    @property
    def n_lists(self):
        return self.params.n_lists

    @property
    def kmeans_n_iters(self):
        return self.params.kmeans_n_iters

    @property
    def kmeans_trainset_fraction(self):
        return self.params.kmeans_trainset_fraction

    @property
    def adaptive_centers(self):
        return self.params.adaptive_centers

    @property
    def conservative_memory_allocation(self):
        return self.params.conservative_memory_allocation


cdef class Index:
    """
    IvfFlat index object. This object stores the trained IvfFlat index state
    which can be used to perform nearest neighbors searches.
    """

    cdef cuvsIvfFlatIndex_t index
    cdef bool trained

    def __cinit__(self):
        self.trained = False
        check_cuvs(cuvsIvfFlatIndexCreate(&self.index))

    def __dealloc__(self):
        check_cuvs(cuvsIvfFlatIndexDestroy(self.index))

    @property
    def trained(self):
        return self.trained

    def __repr__(self):
        return "Index(type=IvfFlat)"

    @property
    def n_lists(self):
        """ The number of inverted lists (clusters) """
        cdef int64_t n_lists = 0
        cuvsIvfFlatIndexGetNLists(self.index, &n_lists)
        return n_lists

    @property
    def dim(self):
        """ dimensionality of the cluster centers """
        cdef int64_t dim = 0
        cuvsIvfFlatIndexGetDim(self.index, &dim)
        return dim

    @property
    def centers(self):
        """ Get the cluster centers corresponding to the lists in the
        original space """
        if not self.trained:
            raise ValueError("Index needs to be built before getting centers")

        output = DeviceTensorView()
        cdef cydlpack.DLManagedTensor * tensor = \
            <cydlpack.DLManagedTensor*><size_t>output.get_handle()
        check_cuvs(cuvsIvfFlatIndexGetCenters(self.index, tensor))
        output.parent = self

        return output


@auto_sync_resources
def build(IndexParams index_params, dataset, resources=None):
    """
    Build the IvfFlat index from the dataset for efficient search.

    Parameters
    ----------
    index_params : :py:class:`cuvs.neighbors.ivf_flat.IndexParams`
    dataset : CUDA array interface compliant matrix shape (n_samples, dim)
        Supported dtype [float32, float16, int8, uint8]
    {resources_docstring}

    Returns
    -------
    index: py:class:`cuvs.neighbors.ivf_flat.Index`

    Examples
    --------

    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat
    >>> n_samples = 50000
    >>> n_features = 50
    >>> n_queries = 1000
    >>> k = 10
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> build_params = ivf_flat.IndexParams(metric="sqeuclidean")
    >>> index = ivf_flat.build(build_params, dataset)
    >>> distances, neighbors = ivf_flat.search(ivf_flat.SearchParams(),
    ...                                        index, dataset,
    ...                                        k)
    >>> distances = cp.asarray(distances)
    >>> neighbors = cp.asarray(neighbors)
    """

    dataset_ai = wrap_array(dataset)
    _check_input_array(dataset_ai, [np.dtype('float32'), np.dtype('float16'),
                                    np.dtype('byte'), np.dtype('ubyte')])

    cdef Index idx = Index()
    cdef cydlpack.DLManagedTensor* dataset_dlpack = \
        cydlpack.dlpack_c(dataset_ai)
    cdef cuvsIvfFlatIndexParams* params = index_params.params

    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()

    with cuda_interruptible():
        check_cuvs(cuvsIvfFlatBuild(
            res,
            params,
            dataset_dlpack,
            idx.index
        ))
        idx.trained = True

    return idx


cdef class SearchParams:
    """
    Supplemental parameters to search IVF-Flat index

    Parameters
    ----------
    n_probes: int
        The number of clusters to search.
    """

    def __cinit__(self):
        cuvsIvfFlatSearchParamsCreate(&self.params)

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsIvfFlatSearchParamsDestroy(self.params))

    def __init__(self, *, n_probes=20):
        self.params.n_probes = n_probes

    def get_handle(self):
        return <size_t> self.params

    @property
    def n_probes(self):
        return self.params.n_probes


@auto_sync_resources
@auto_convert_output
def search(SearchParams search_params,
           Index index,
           queries,
           k,
           neighbors=None,
           distances=None,
           resources=None,
           filter=None):
    """
    Find the k nearest neighbors for each query.

    Parameters
    ----------
    search_params : py:class:`cuvs.neighbors.ivf_flat.SearchParams`
    index : py:class:`cuvs.neighbors.ivf_flat.Index`
        Trained IvfFlat index.
    queries : CUDA array interface compliant matrix shape (n_samples, dim)
        Supported dtype [float32, float16, int8, uint8]
    k : int
        The number of neighbors.
    neighbors : Optional CUDA array interface compliant matrix shape
                (n_queries, k), dtype int64_t. If supplied, neighbor
                indices will be written here in-place. (default None)
    distances : Optional CUDA array interface compliant matrix shape
                (n_queries, k) If supplied, the distances to the
                neighbors will be written here in-place. (default None)
    filter:     Optional cuvs.neighbors.cuvsFilter can be used to filter
                neighbors based on a given bitset. (default None)
    {resources_docstring}

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat
    >>> n_samples = 50000
    >>> n_features = 50
    >>> n_queries = 1000
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> # Build the index
    >>> index = ivf_flat.build(ivf_flat.IndexParams(), dataset)
    >>>
    >>> # Search using the built index
    >>> queries = cp.random.random_sample((n_queries, n_features),
    ...                                   dtype=cp.float32)
    >>> k = 10
    >>> search_params = ivf_flat.SearchParams(n_probes=20)
    >>>
    >>> distances, neighbors = ivf_flat.search(search_params, index, queries,
    ...                                     k)
    """
    if not index.trained:
        raise ValueError("Index needs to be built before calling search.")

    queries_cai = wrap_array(queries)
    _check_input_array(queries_cai, [np.dtype('float32'), np.dtype('float16'),
                                     np.dtype('byte'), np.dtype('ubyte')])

    cdef uint32_t n_queries = queries_cai.shape[0]

    if neighbors is None:
        neighbors = device_ndarray.empty((n_queries, k), dtype='int64')

    neighbors_cai = wrap_array(neighbors)
    _check_input_array(neighbors_cai, [np.dtype('int64')],
                       exp_rows=n_queries, exp_cols=k)

    if distances is None:
        distances = device_ndarray.empty((n_queries, k), dtype='float32')

    distances_cai = wrap_array(distances)
    _check_input_array(distances_cai, [np.dtype('float32')],
                       exp_rows=n_queries, exp_cols=k)

    if filter is None:
        filter = no_filter()

    cdef cuvsIvfFlatSearchParams* params = search_params.params
    cdef cuvsError_t search_status
    cdef cydlpack.DLManagedTensor* queries_dlpack = \
        cydlpack.dlpack_c(queries_cai)
    cdef cydlpack.DLManagedTensor* neighbors_dlpack = \
        cydlpack.dlpack_c(neighbors_cai)
    cdef cydlpack.DLManagedTensor* distances_dlpack = \
        cydlpack.dlpack_c(distances_cai)
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()

    with cuda_interruptible():
        check_cuvs(cuvsIvfFlatSearch(
            res,
            params,
            index.index,
            queries_dlpack,
            neighbors_dlpack,
            distances_dlpack,
            filter.prefilter
        ))

    return (distances, neighbors)


cdef class RangeSearchParams:
    """
    Supplemental parameters of an IVF-Flat range search.

    Parameters
    ----------
    capacity_hint : int, default = 0
        Pairs reserved for the first search pass (0: a default from the
        number of queries). It does not change the result: the queries
        whose rows do not fit are searched again with exactly the space they
        need. Not used with ``max_k``.
    max_k : int, default = 0
        At most ``max_k`` pairs per query (0: no cap). A query with more
        pairs gets a row of ``max_k`` of them, chosen by ``select``; rows of
        at most ``max_k`` pairs are the uncapped answer. IVF-Flat still
        scans every probed row, so the counts written to the
        ``total_neighbors`` output of :py:func:`range_search` stay exact.
    """

    def __cinit__(self):
        self.params = NULL
        check_cuvs(cuvsIvfFlatRangeSearchParamsCreate(&self.params))

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsIvfFlatRangeSearchParamsDestroy(self.params))

    def __init__(self, *, capacity_hint=0, max_k=0):
        self.params.capacity_hint = capacity_hint
        self.params.max_k = max_k

    def get_handle(self):
        return <size_t> self.params

    @property
    def max_k(self):
        return self.params.max_k

    @property
    def capacity_hint(self):
        return self.params.capacity_hint


def _device_float_vector(x, name):
    """ A float32 vector on the device (host input is copied). """
    if not hasattr(x, "__cuda_array_interface__"):
        x = device_ndarray(
            np.ascontiguousarray(np.asarray(x, dtype=np.float32).ravel()))
    x_ai = wrap_array(x)
    _check_input_array(x_ai, [np.dtype('float32')])
    if len(x_ai.shape) != 1:
        raise ValueError(f"{name} must be a vector")
    return x, x_ai


def _radius_vector(radius):
    """
    The radius argument of the C API: a host float32 array [1] for a scalar
    radius, a device float32 vector for per-query radii.
    """
    if np.ndim(radius) == 0:
        r = np.array([float(radius)], dtype=np.float32)
        return r, wrap_array(r)
    return _device_float_vector(radius, "radius")


cdef _copy_range_result(cuvsResources_t res, cuvsRangeResult_t result,
                        int which, out):
    """ Copies a component of an owning range result into `out`. """
    cdef cydlpack.DLManagedTensor view
    if which == 0:
        check_cuvs(cuvsRangeResultGetRowOffsets(result, &view))
    elif which == 1:
        check_cuvs(cuvsRangeResultGetIndices(result, &view))
    else:
        check_cuvs(cuvsRangeResultGetDistances(result, &view))
    cdef cydlpack.DLManagedTensor* dst = cydlpack.dlpack_c(wrap_array(out))
    try:
        check_cuvs(cuvsMatrixCopy(res, &view, dst))
    finally:
        view.deleter(&view)
        dst.deleter(dst)


@auto_sync_resources
@auto_convert_output
def range_search(RangeSearchParams search_params not None,
                 Index index not None,
                 queries,
                 radius,
                 *,
                 probe_margins=None,
                 probe_list_spreads=None,
                 filter=None,
                 calibration=None,
                 total_neighbors=None,
                 status=None,
                 resources=None):
    """
    Find, for every query, every indexed vector within the query's radius.

    The distance must be at most the radius for the "sqeuclidean",
    "euclidean" and "cosine" metrics, and the similarity at least the radius
    for "inner_product". IVF-Flat scans the lists within the probe margins,
    or every list without margins; within the scanned lists the answer is
    exact. The result is a CSR matrix: the pairs of query ``q`` are
    ``indices[row_offsets[q]:row_offsets[q + 1]]`` (sorted by increasing
    index) and the matching ``distances``. With ``search_params.max_k``, a
    row holds at most ``max_k`` pairs.

    Parameters
    ----------
    search_params : py:class:`cuvs.neighbors.ivf_flat.RangeSearchParams`
    index : py:class:`cuvs.neighbors.ivf_flat.Index`
        Trained IvfFlat index; metric "sqeuclidean", "euclidean",
        "inner_product" or "cosine".
    queries : CUDA array interface compliant matrix shape (n_queries, dim)
        Supported dtype [float32, float16, int8, uint8], the dtype of the
        index (a float16 index also takes float32 queries).
    radius : float, or array of float32 shape (n_queries,)
        One radius for all queries, or one per query.
    probe_margins : Optional array of float32 shape (n_queries,) or (1,)
        Probe margins, e.g. from
        :py:func:`cuvs.neighbors.range_calibration.compute_probe_margins`
        (default None: every list is scanned).
    probe_list_spreads : Optional array of float32 shape (n_lists,)
        The list spreads of a cap-rule calibration, which its margins need
        (see :py:func:`cuvs.neighbors.range_calibration.compute_probe_margins`;
        default None: gap-rule margins).
    filter : Optional cuvs.neighbors.cuvsFilter can be used to filter
        neighbors based on a given bitset. (default None)
    calibration : Optional
        py:class:`cuvs.neighbors.range_calibration.RangeCalibration` of this
        index: its probe margins for the radii (and its list spreads for the
        cap rule) are computed here, instead of passing ``probe_margins``.
    total_neighbors : Optional CUDA array interface compliant vector shape
        (n_queries,), dtype int64. If supplied, the number of pairs of every
        query is written here in place: exact, also beyond
        ``search_params.max_k`` (a row was truncated when its count exceeds
        its length).
    status : Optional CUDA array interface compliant vector shape
        (n_queries,), dtype uint8. If supplied, the final status of every
        query is written here in place: ``RANGE_COMPLETE``, or
        ``RANGE_TRUNCATED`` when the query has more pairs than its row of
        ``search_params.max_k`` holds.
    {resources_docstring}

    Returns
    -------
    distances : device array of float32, shape (n_pairs,)
    indices : device array of int64, shape (n_pairs,)
    row_offsets : device array of int64, shape (n_queries + 1,)

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat
    >>> n_samples = 10000
    >>> n_features = 16
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> index = ivf_flat.build(ivf_flat.IndexParams(n_lists=64), dataset)
    >>> queries = dataset[:10]
    >>> distances, indices, row_offsets = ivf_flat.range_search(
    ...     ivf_flat.RangeSearchParams(), index, queries, 0.5)
    >>> offsets = cp.asnumpy(cp.asarray(row_offsets))
    >>> neighbors_of_query_0 = cp.asarray(indices)[offsets[0]:offsets[1]]
    >>> # at most 5 pairs per query, with every query's full count and status
    >>> totals = cp.empty(10, dtype=cp.int64)
    >>> status = cp.empty(10, dtype=cp.uint8)
    >>> distances, indices, row_offsets = ivf_flat.range_search(
    ...     ivf_flat.RangeSearchParams(max_k=5), index, queries, 0.5,
    ...     total_neighbors=totals, status=status)
    >>> truncated = status == ivf_flat.RANGE_TRUNCATED
    >>> bool((totals[truncated] > 5).all())
    True
    """
    if not index.trained:
        raise ValueError("Index needs to be built before calling search.")

    queries_cai = wrap_array(queries)
    _check_input_array(queries_cai, [np.dtype('float32'), np.dtype('float16'),
                                     np.dtype('byte'), np.dtype('ubyte')])
    cdef int64_t n_queries = queries_cai.shape[0]
    radius, radius_ai = _radius_vector(radius)
    if radius_ai.shape[0] not in (1, n_queries):
        raise ValueError("radius must hold one radius, or one per query")
    if calibration is not None:
        if probe_margins is not None or probe_list_spreads is not None:
            raise ValueError("pass either calibration or probe_margins and "
                             "probe_list_spreads")
        if calibration.rule == "cap":
            probe_list_spreads = device_ndarray.empty(
                (len(calibration.list_spreads),), dtype='float32')
        probe_margins = compute_probe_margins(
            calibration, radius, list_spreads=probe_list_spreads,
            resources=resources)
    margins_ai = None
    if probe_margins is not None:
        probe_margins, margins_ai = _device_float_vector(probe_margins,
                                                         "probe_margins")
        if margins_ai.shape[0] not in (1, n_queries):
            raise ValueError(
                "probe_margins must hold one margin, or one per query")
    spreads_ai = None
    if probe_list_spreads is not None:
        probe_list_spreads, spreads_ai = _device_float_vector(
            probe_list_spreads, "probe_list_spreads")
    totals_ai = None
    if total_neighbors is not None:
        if not hasattr(total_neighbors, "__cuda_array_interface__"):
            raise ValueError("total_neighbors must be a device array")
        totals_ai = wrap_array(total_neighbors)
        _check_input_array(totals_ai, [np.dtype('int64')])
        if len(totals_ai.shape) != 1 or totals_ai.shape[0] != n_queries:
            raise ValueError("total_neighbors must hold one count per query")
    status_ai = None
    if status is not None:
        if not hasattr(status, "__cuda_array_interface__"):
            raise ValueError("status must be a device array")
        status_ai = wrap_array(status)
        _check_input_array(status_ai, [np.dtype('uint8')])
        if len(status_ai.shape) != 1 or status_ai.shape[0] != n_queries:
            raise ValueError("status must hold one status per query")
    if filter is None:
        filter = no_filter()

    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef int64_t nnz = 0
    cdef cuvsRangeResult_t result = NULL
    cdef cydlpack.DLManagedTensor* queries_dl = cydlpack.dlpack_c(queries_cai)
    cdef cydlpack.DLManagedTensor* radius_dl = cydlpack.dlpack_c(radius_ai)
    cdef cydlpack.DLManagedTensor* margins_dl = NULL
    cdef cydlpack.DLManagedTensor* spreads_dl = NULL
    cdef cydlpack.DLManagedTensor* totals_dl = NULL
    cdef cydlpack.DLManagedTensor* status_dl = NULL
    if margins_ai is not None:
        margins_dl = cydlpack.dlpack_c(margins_ai)
    if spreads_ai is not None:
        spreads_dl = cydlpack.dlpack_c(spreads_ai)
    if totals_ai is not None:
        totals_dl = cydlpack.dlpack_c(totals_ai)
    if status_ai is not None:
        status_dl = cydlpack.dlpack_c(status_ai)
    try:
        check_cuvs(cuvsRangeResultCreate(&result))
        with cuda_interruptible():
            check_cuvs(cuvsIvfFlatRangeSearchAlloc(
                res,
                search_params.params,
                index.index,
                queries_dl,
                radius_dl,
                margins_dl,
                spreads_dl,
                result,
                status_dl,
                totals_dl,
                filter.prefilter
            ))
        check_cuvs(cuvsRangeResultGetNnz(result, &nnz))
        row_offsets = device_ndarray.empty((n_queries + 1,), dtype='int64')
        indices = device_ndarray.empty((nnz,), dtype='int64')
        distances = device_ndarray.empty((nnz,), dtype='float32')
        _copy_range_result(res, result, 0, row_offsets)
        _copy_range_result(res, result, 1, indices)
        _copy_range_result(res, result, 2, distances)
        # the result's memory is released below: finish the copies first
        check_cuvs(cuvsStreamSync(res))
    finally:
        if result != NULL:
            check_cuvs(cuvsRangeResultDestroy(result))
        queries_dl.deleter(queries_dl)
        radius_dl.deleter(radius_dl)
        if margins_dl != NULL:
            margins_dl.deleter(margins_dl)
        if spreads_dl != NULL:
            spreads_dl.deleter(spreads_dl)
        if totals_dl != NULL:
            totals_dl.deleter(totals_dl)
        if status_dl != NULL:
            status_dl.deleter(status_dl)

    return (distances, indices, row_offsets)


@auto_sync_resources
def calibrate_range(Index index not None, queries, radii, *, coverage=0.995,
                    alpha=0.008, ground_truth=None, rule=None,
                    list_spread_quantile=0.99, resources=None):
    """
    Calibrate the probe margins of the index for range search.

    For each radius, the margin is chosen so that the scanned lists hold at
    least ``coverage`` of each tuning query's matches, for all but a share
    ``alpha`` of queries distributed like the tuning queries (split-conformal
    rule). By default the margins of both probe rules are computed (the gap
    rule, and the cap rule, whose margins are multiples of each list's
    spread) and the rule that probes fewer rows for the tuning queries is
    kept; search with ``calibration=`` to apply either. Indexes with adaptive
    centers are rejected.

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_flat.Index`
    queries : CUDA array interface compliant matrix shape (n_queries, dim)
        Tuning queries, distributed like the queries the index will be
        searched with.
    radii : sequence of float
        The calibration radii (1 to 32), spanning the radii of the searches.
    coverage : float, default = 0.995
        Share of each tuning query's matches the scanned lists must hold.
    alpha : float, default = 0.008
        Share of tuning queries allowed below that coverage.
    ground_truth : Optional tuple (distances, indices, row_offsets)
        The exact matches of the tuning queries at a radius at least as
        loose as every calibration radius, as returned by
        :py:func:`range_search` (default None: computed by a range search of
        every list).
    rule : Optional str
        "gap" or "cap" to calibrate that probe rule (default None: the one
        that probes fewer rows).
    list_spread_quantile : float, default = 0.99
        Quantile of the distances (angles for "inner_product" and "cosine")
        of each list's rows to its centroid that is the list's spread in the
        cap rule.
    {resources_docstring}

    Returns
    -------
    calibration : py:class:`cuvs.neighbors.range_calibration.RangeCalibration`

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat, range_calibration
    >>> n_samples = 10000
    >>> n_features = 16
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> index = ivf_flat.build(ivf_flat.IndexParams(n_lists=64), dataset)
    >>> tuning = cp.random.random_sample((500, n_features), dtype=cp.float32)
    >>> cal = ivf_flat.calibrate_range(index, tuning, [0.4, 0.6])
    >>> cal.rule in ("gap", "cap")
    True
    >>> queries = cp.random.random_sample((10, n_features), dtype=cp.float32)
    >>> radii = cp.full(10, 0.5, dtype=cp.float32)
    >>> distances, indices, row_offsets = ivf_flat.range_search(
    ...     ivf_flat.RangeSearchParams(), index, queries, radii,
    ...     calibration=cal)
    """
    if not index.trained:
        raise ValueError("Index needs to be built before calibrating.")
    queries_cai = wrap_array(queries)
    _check_input_array(queries_cai, [np.dtype('float32'), np.dtype('float16'),
                                     np.dtype('byte'), np.dtype('ubyte')])
    radii_np = np.ascontiguousarray(
        np.asarray(radii, dtype=np.float32).ravel())
    rules = {None: CUVS_RANGE_PROBE_RULE_AUTO,
             "gap": CUVS_RANGE_PROBE_RULE_GAP,
             "cap": CUVS_RANGE_PROBE_RULE_CAP}
    if rule not in rules:
        raise ValueError(f"rule must be None, 'gap' or 'cap', not {rule!r}")

    gt = []
    if ground_truth is not None:
        gt_distances, gt_indices, gt_offsets = ground_truth
        for x, dt in ((gt_offsets, 'int64'), (gt_indices, 'int64'),
                      (gt_distances, 'float32')):
            if not hasattr(x, "__cuda_array_interface__"):
                x = device_ndarray(np.ascontiguousarray(x, dtype=dt))
            x_ai = wrap_array(x)
            _check_input_array(x_ai, [np.dtype(dt)])
            gt.append((x, x_ai))
        if gt[0][1].shape[0] != queries_cai.shape[0] + 1:
            raise ValueError("ground_truth row_offsets must have "
                             "n_queries + 1 elements")

    cdef RangeCalibration cal = RangeCalibration()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef cuvsRangeCalibrationParams_t params = NULL
    cdef cydlpack.DLManagedTensor* queries_dl = cydlpack.dlpack_c(queries_cai)
    cdef cydlpack.DLManagedTensor* gt_dl[3]
    cdef int i
    gt_dl[0] = gt_dl[1] = gt_dl[2] = NULL
    try:
        for i in range(len(gt)):
            gt_dl[i] = cydlpack.dlpack_c(gt[i][1])
        check_cuvs(cuvsRangeCalibrationParamsCreate(&params))
        params.radii = <const float*><uintptr_t>radii_np.ctypes.data
        params.n_radii = radii_np.shape[0]
        params.coverage = coverage
        params.alpha = alpha
        params.list_spread_quantile = list_spread_quantile
        params.rule = <cuvsRangeProbeRule><int>rules[rule]
        with cuda_interruptible():
            check_cuvs(cuvsIvfFlatCalibrateRange(
                res,
                params,
                index.index,
                queries_dl,
                gt_dl[0],
                gt_dl[1],
                gt_dl[2],
                cal.calibration
            ))
    finally:
        if params != NULL:
            check_cuvs(cuvsRangeCalibrationParamsDestroy(params))
        queries_dl.deleter(queries_dl)
        for i in range(3):
            if gt_dl[i] != NULL:
                gt_dl[i].deleter(gt_dl[i])
    return cal


@auto_sync_resources
def is_calibration_of(RangeCalibration calibration not None,
                      Index index not None, resources=None):
    """
    Whether a calibration was computed for this index (same metric, number
    of lists, dimension and centroids), or is a uniform calibration of its
    metric.

    Parameters
    ----------
    calibration : py:class:`cuvs.neighbors.range_calibration.RangeCalibration`
    index : py:class:`cuvs.neighbors.ivf_flat.Index`
    {resources_docstring}

    Returns
    -------
    bool
    """
    cdef bool out = False
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    check_cuvs(cuvsIvfFlatIsCalibrationOf(res, calibration.calibration,
                                          index.index, &out))
    return out


@auto_sync_resources
def save(filename, Index index, bool include_dataset=True, resources=None):
    """
    Saves the index to a file.

    Saving / loading the index is experimental. The serialization format is
    subject to change.

    Parameters
    ----------
    filename : string
        Name of the file.
    index : Index
        Trained IVF-Flat index.
    {resources_docstring}

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat
    >>> n_samples = 50000
    >>> n_features = 50
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> # Build index
    >>> index = ivf_flat.build(ivf_flat.IndexParams(), dataset)
    >>> # Serialize and deserialize the ivf_flat index built
    >>> ivf_flat.save("my_index.bin", index)
    >>> index_loaded = ivf_flat.load("my_index.bin")
    """
    cdef string c_filename = filename.encode('utf-8')
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    check_cuvs(cuvsIvfFlatSerialize(res,
                                    c_filename.c_str(),
                                    index.index))


@auto_sync_resources
def load(filename, resources=None):
    """
    Loads index from file.

    Saving / loading the index is experimental. The serialization format is
    subject to change, therefore loading an index saved with a previous
    version of cuvs is not guaranteed to work.

    Parameters
    ----------
    filename : string
        Name of the file.
    {resources_docstring}

    Returns
    -------
    index : Index

    """
    cdef Index idx = Index()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef string c_filename = filename.encode('utf-8')

    check_cuvs(cuvsIvfFlatDeserialize(
        res,
        c_filename.c_str(),
        idx.index
    ))
    idx.trained = True
    return idx


@auto_sync_resources
def extend(Index index, new_vectors, new_indices, resources=None):
    """
    Extend an existing index with new vectors.

    The input array can be either CUDA array interface compliant matrix or
    array interface compliant matrix in host memory.


    Parameters
    ----------
    index : ivf_flat.Index
        Trained ivf_flat object.
    new_vectors : array interface compliant matrix shape (n_samples, dim)
        Supported dtype [float32, float16, int8, uint8]
    new_indices : array interface compliant vector shape (n_samples)
        Supported dtype [int64]
    {resources_docstring}

    Returns
    -------
    index: py:class:`cuvs.neighbors.ivf_flat.Index`

    Examples
    --------

    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat
    >>> n_samples = 50000
    >>> n_features = 50
    >>> n_queries = 1000
    >>> dataset = cp.random.random_sample((n_samples, n_features),
    ...                                   dtype=cp.float32)
    >>> index = ivf_flat.build(ivf_flat.IndexParams(), dataset)
    >>> n_rows = 100
    >>> more_data = cp.random.random_sample((n_rows, n_features),
    ...                                     dtype=cp.float32)
    >>> indices = n_samples + cp.arange(n_rows, dtype=cp.int64)
    >>> index = ivf_flat.extend(index, more_data, indices)
    >>> # Search using the built index
    >>> queries = cp.random.random_sample((n_queries, n_features),
    ...                                   dtype=cp.float32)
    >>> distances, neighbors = ivf_flat.search(ivf_flat.SearchParams(),
    ...                                      index, queries,
    ...                                      k=10)
    """

    new_vectors_ai = wrap_array(new_vectors)
    _check_input_array(new_vectors_ai,
                       [np.dtype('float32'), np.dtype('float16'),
                        np.dtype('byte'), np.dtype('ubyte')])

    new_indices_ai = wrap_array(new_indices)
    _check_input_array(new_indices_ai, [np.dtype('int64')])
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()

    cdef cydlpack.DLManagedTensor* new_vectors_dlpack = \
        cydlpack.dlpack_c(new_vectors_ai)

    cdef cydlpack.DLManagedTensor* new_indices_dlpack = \
        cydlpack.dlpack_c(new_indices_ai)

    with cuda_interruptible():
        check_cuvs(cuvsIvfFlatExtend(
            res,
            new_vectors_dlpack,
            new_indices_dlpack,
            index.index
        ))

    return index
