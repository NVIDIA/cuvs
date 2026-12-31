#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cython: language_level=3

import numpy as np

from cuvs.common.resources import auto_sync_resources

from libc.stdint cimport int64_t, uint32_t, uintptr_t
from libcpp.string cimport string

from cuvs.common cimport cydlpack
from cuvs.common.c_api cimport cuvsMatrixCopy, cuvsResources_t
from cuvs.distance_type cimport cuvsDistanceType

from pylibraft.common import auto_convert_output, device_ndarray
from pylibraft.common.cai_wrapper import wrap_array

from cuvs.common.exceptions import check_cuvs
from cuvs.distance import DISTANCE_NAMES, DISTANCE_TYPES
from cuvs.neighbors.common import _check_input_array


# Argument and result helpers shared by the range-search bindings of the
# indexes.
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


cdef class RangeCalibration:
    """
    Probe margins of an IVF index for range search, at a set of radii.

    An IVF range search scans, for each query, the lists whose gap to the
    query's radius is within the query's probe margin, or every list
    without margins. A calibration holds the margins learned from tuning
    queries at a few radii (see ``cuvs.neighbors.ivf_flat.calibrate_range``),
    with the fingerprint of the index they were computed for, and
    :py:func:`compute_probe_margins` turns it into the per-query margins of
    a search. A radius between two calibrated radii gets the larger of their
    margins; a radius outside the calibrated range gets an infinite margin
    (every list).

    A calibration measures its margins with one of two probe rules
    (:py:attr:`rule`): "gap", the gap of a list to the radius, or "cap", the
    gap in units of each list's spread (:py:attr:`list_spreads`). A search
    with cap-rule margins must also be given the list spreads (see
    :py:func:`compute_probe_margins`).

    A new ``RangeCalibration()`` is empty: it gives every radius an infinite
    margin.

    Examples
    --------
    >>> import numpy as np
    >>> from cuvs.neighbors import range_calibration
    >>> cal = range_calibration.RangeCalibration.uniform("sqeuclidean", 0.5)
    >>> cal.metric
    'sqeuclidean'
    >>> margins = range_calibration.compute_probe_margins(
    ...     cal, np.array([1.0, 2.0], dtype=np.float32))
    """

    def __cinit__(self):
        self.calibration = NULL
        check_cuvs(cuvsRangeCalibrationCreate(&self.calibration))

    def __dealloc__(self):
        if self.calibration != NULL:
            check_cuvs(cuvsRangeCalibrationDestroy(self.calibration))

    @staticmethod
    def uniform(metric, margin):
        """
        A calibration that gives every radius the same probe margin, for
        any index of the given metric.

        Parameters
        ----------
        metric : str
            The index metric, e.g. "sqeuclidean" or "inner_product".
        margin : float
            The probe margin (``float("inf")``: every list).
        """
        cdef RangeCalibration cal = RangeCalibration()
        check_cuvs(cuvsRangeCalibrationSetUniform(
            cal.calibration, <cuvsDistanceType>DISTANCE_TYPES[metric],
            <float>margin))
        return cal

    def _points(self):
        cdef uint32_t n = 0
        check_cuvs(cuvsRangeCalibrationGetNPoints(self.calibration, &n))
        radii = np.zeros(n, dtype=np.float32)
        margins = np.zeros(n, dtype=np.float32)
        n_queries = np.zeros(n, dtype=np.int64)
        if n > 0:
            check_cuvs(cuvsRangeCalibrationGetPoints(
                self.calibration,
                <float*><uintptr_t>radii.ctypes.data,
                <float*><uintptr_t>margins.ctypes.data,
                <int64_t*><uintptr_t>n_queries.ctypes.data))
        return radii, margins, n_queries

    def _info(self):
        cdef cuvsDistanceType metric
        cdef double coverage = 0
        cdef double alpha = 0
        cdef cuvsRangeProbeRule rule = CUVS_RANGE_PROBE_RULE_GAP
        check_cuvs(cuvsRangeCalibrationGetInfo(
            self.calibration, &metric, &coverage, &alpha, &rule))
        return metric, coverage, alpha, rule

    @property
    def radii(self):
        """ The calibrated radii (numpy float32 array). """
        return self._points()[0]

    @property
    def margins(self):
        """ The probe margin at each calibrated radius (numpy float32). """
        return self._points()[1]

    @property
    def n_queries(self):
        """ Tuning queries with matches at each calibrated radius. """
        return self._points()[2]

    @property
    def metric(self):
        """ The metric of the index the calibration is for. """
        return DISTANCE_NAMES[self._info()[0]]

    @property
    def coverage(self):
        """ The per-query coverage the margins were computed for. """
        return self._info()[1]

    @property
    def alpha(self):
        """ The miscoverage level the margins were computed for. """
        return self._info()[2]

    @property
    def rule(self):
        """ How the margins are measured: "gap" or "cap". """
        return "cap" if self._info()[3] == CUVS_RANGE_PROBE_RULE_CAP else "gap"

    @property
    def list_spreads(self):
        """
        The per-list spreads of a cap-rule calibration (numpy float32, one per
        list of the index; empty for the gap rule).
        """
        cdef uint32_t n = 0
        check_cuvs(cuvsRangeCalibrationGetListSpreads(self.calibration, &n,
                                                      NULL))
        spreads = np.zeros(n, dtype=np.float32)
        if n > 0:
            check_cuvs(cuvsRangeCalibrationGetListSpreads(
                self.calibration, &n,
                <float*><uintptr_t>spreads.ctypes.data))
        return spreads

    @property
    def empty(self):
        """ Whether the calibration has no points (every list is probed). """
        cdef uint32_t n = 0
        check_cuvs(cuvsRangeCalibrationGetNPoints(self.calibration, &n))
        return n == 0

    def get_handle(self):
        return <uintptr_t>self.calibration

    def __repr__(self):
        if self.empty:
            return "RangeCalibration(empty)"
        return (f"RangeCalibration(metric={self.metric!r}, "
                f"rule={self.rule!r}, "
                f"radii={self.radii.tolist()}, "
                f"margins={self.margins.tolist()})")


@auto_sync_resources
@auto_convert_output
def compute_probe_margins(RangeCalibration calibration not None, radii,
                          margins=None, list_spreads=None, resources=None):
    """
    The probe margin of every radius of a batch, on the device.

    A cap-rule calibration's margins go with its per-list spreads: pass a
    ``list_spreads`` output (or search with ``calibration=``, which computes
    both).

    Parameters
    ----------
    calibration : RangeCalibration
    radii : array of float32, shape (n,)
        The radii; host arrays are copied to the device.
    margins : Optional CUDA array interface compliant vector shape (n,),
        dtype float32. If supplied, the margins are written here in-place.
    list_spreads : Optional CUDA array interface compliant vector, dtype
        float32, of ``len(calibration.list_spreads)`` elements: the list
        spreads of a cap-rule calibration are written here (nothing for the
        gap rule). Required for a cap-rule calibration.
    {resources_docstring}

    Returns
    -------
    margins : device array of float32, shape (n,)

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import range_calibration
    >>> cal = range_calibration.RangeCalibration.uniform("inner_product", 0.1)
    >>> radii = cp.full(10, 0.5, dtype=cp.float32)
    >>> margins = range_calibration.compute_probe_margins(cal, radii)
    """
    if not hasattr(radii, "__cuda_array_interface__"):
        radii = device_ndarray(
            np.ascontiguousarray(np.asarray(radii, dtype=np.float32).ravel()))
    radii_ai = wrap_array(radii)
    _check_input_array(radii_ai, [np.dtype('float32')])
    cdef int64_t n = radii_ai.shape[0]
    if margins is None:
        margins = device_ndarray.empty((n,), dtype='float32')
    margins_ai = wrap_array(margins)
    _check_input_array(margins_ai, [np.dtype('float32')], exp_rows=n)
    spreads_ai = None
    if list_spreads is not None:
        spreads_ai = wrap_array(list_spreads)
        _check_input_array(spreads_ai, [np.dtype('float32')])
    elif calibration.rule == "cap":
        raise ValueError(
            "a cap-rule calibration's margins need its list spreads: pass "
            "list_spreads, or search with calibration=")

    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef cydlpack.DLManagedTensor* radii_dl = cydlpack.dlpack_c(radii_ai)
    cdef cydlpack.DLManagedTensor* margins_dl = cydlpack.dlpack_c(margins_ai)
    cdef cydlpack.DLManagedTensor* spreads_dl = NULL
    try:
        if spreads_ai is not None:
            spreads_dl = cydlpack.dlpack_c(spreads_ai)
        check_cuvs(cuvsComputeProbeMargins(res, calibration.calibration,
                                           radii_dl, margins_dl, spreads_dl))
    finally:
        radii_dl.deleter(radii_dl)
        margins_dl.deleter(margins_dl)
        if spreads_dl != NULL:
            spreads_dl.deleter(spreads_dl)
    return margins


@auto_sync_resources
def save(filename, RangeCalibration calibration not None, resources=None):
    """
    Saves a calibration to a file.

    Parameters
    ----------
    filename : string
        Name of the file.
    calibration : RangeCalibration
    {resources_docstring}

    Examples
    --------
    >>> from cuvs.neighbors import range_calibration
    >>> cal = range_calibration.RangeCalibration.uniform("sqeuclidean", 2.0)
    >>> range_calibration.save("my_calibration.bin", cal)
    >>> loaded = range_calibration.load("my_calibration.bin")
    """
    cdef string c_filename = filename.encode('utf-8')
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    check_cuvs(cuvsRangeCalibrationSerialize(res, c_filename.c_str(),
                                             calibration.calibration))


@auto_sync_resources
def load(filename, resources=None):
    """
    Loads a calibration from a file.

    Parameters
    ----------
    filename : string
        Name of the file.
    {resources_docstring}

    Returns
    -------
    calibration : RangeCalibration
    """
    cdef RangeCalibration cal = RangeCalibration()
    cdef string c_filename = filename.encode('utf-8')
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    check_cuvs(cuvsRangeCalibrationDeserialize(res, c_filename.c_str(),
                                               cal.calibration))
    return cal


# The per-query statuses of a range search (the ``status`` output of the
# indexes' ``range_search``, which run the owning form): RANGE_COMPLETE, or
# RANGE_TRUNCATED for a row capped at ``max_k`` pairs. RANGE_OVERFLOW and
# RANGE_INCOMPLETE occur only in the C API's caller-owned form (see
# cuvs/neighbors/range_search.h); the owning form searches such queries again.
RANGE_COMPLETE = <int>CUVS_RANGE_COMPLETE
RANGE_OVERFLOW = <int>CUVS_RANGE_OVERFLOW
RANGE_INCOMPLETE = <int>CUVS_RANGE_INCOMPLETE
RANGE_TRUNCATED = <int>CUVS_RANGE_TRUNCATED
