#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# cython: language_level=3

import os

import numpy as np

from cuvs.common.resources import auto_sync_resources

from libc.stdint cimport int64_t, uint32_t, uint64_t, uintptr_t
from libcpp cimport bool
from libcpp.string cimport string

from cuvs.cluster.kmeans.kmeans cimport cuvsKMeansType
from cuvs.common cimport cydlpack
from cuvs.common.c_api cimport cuvsResources_t, cuvsStreamSync
from cuvs.distance_type cimport cuvsDistanceType
from cuvs.neighbors.range_calibration.range_calibration cimport (
    CUVS_RANGE_SELECT_ANY,
    CUVS_RANGE_SELECT_BEST,
    RangeCalibration,
    _copy_range_result,
    cuvsRangeCalibrationParams_t,
    cuvsRangeCalibrationParamsCreate,
    cuvsRangeCalibrationParamsDestroy,
    cuvsRangeResult_t,
    cuvsRangeResultCreate,
    cuvsRangeResultDestroy,
    cuvsRangeResultGetNnz,
)

from pylibraft.common import auto_convert_output, device_ndarray
from pylibraft.common.cai_wrapper import wrap_array
from pylibraft.common.interruptible import cuda_interruptible

from cuvs.common.exceptions import check_cuvs
from cuvs.distance import DISTANCE_NAMES, DISTANCE_TYPES
from cuvs.neighbors.common import _check_input_array
from cuvs.neighbors.filters import no_filter
from cuvs.neighbors.range_calibration import compute_probe_margins
from cuvs.neighbors.range_calibration.range_calibration import (
    _device_float_vector,
    _radius_vector,
)

_ROTATIONS = {
    "haar": CUVS_IVF_RABITQ_BITPLANE_ROTATION_HAAR,
    "fht_kac": CUVS_IVF_RABITQ_BITPLANE_ROTATION_FHT_KAC,
}
_PLACEMENTS = {
    "device": CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE,
    "host": CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_HOST,
}
_IO_MODES = {
    "pinned": CUVS_IVF_RABITQ_BITPLANE_IO_PINNED,
    "buffered": CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
    "direct": CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT,
}
# a level file's levels on the file are read buffered or direct; the levels
# in pinned host memory are given by its host_levels
_LEVEL_IO_MODES = {
    "buffered": CUVS_IVF_RABITQ_BITPLANE_IO_BUFFERED,
    "direct": CUVS_IVF_RABITQ_BITPLANE_IO_DIRECT,
}
_LEVEL_PLACEMENTS = {
    CUVS_IVF_RABITQ_BITPLANE_LEVEL_DEVICE: "device",
    CUVS_IVF_RABITQ_BITPLANE_LEVEL_HOST: "host",
    CUVS_IVF_RABITQ_BITPLANE_LEVEL_FILE: "file",
}
_ROW_ORDERS = {
    "dataset": CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_DATASET,
    "index": CUVS_IVF_RABITQ_BITPLANE_ROW_ORDER_INDEX,
}
_FACTOR_DTYPES = {
    "float32": CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT32,
    "float16": CUVS_IVF_RABITQ_BITPLANE_FACTOR_FLOAT16,
}
_RECORD_LAYOUTS = {
    "aligned": CUVS_IVF_RABITQ_BITPLANE_RECORD_ALIGNED,
    "packed": CUVS_IVF_RABITQ_BITPLANE_RECORD_PACKED,
}
_KMEANS_TYPES = {
    "balanced": cuvsKMeansType.CUVS_KMEANS_TYPE_KMEANS_BALANCED,
    "lloyd": cuvsKMeansType.CUVS_KMEANS_TYPE_KMEANS,
}
_RANGE_SELECTS = {"any": CUVS_RANGE_SELECT_ANY, "best": CUVS_RANGE_SELECT_BEST}
_SCAN_KERNELS = {
    "auto": CUVS_IVF_RABITQ_BITPLANE_SCAN_AUTO,
    "dp4a": CUVS_IVF_RABITQ_BITPLANE_SCAN_DP4A,
    "mma": CUVS_IVF_RABITQ_BITPLANE_SCAN_MMA,
}


def _choice(table, value, name):
    if value not in table:
        raise ValueError(f"{name} must be one of {sorted(table)}, "
                         f"not {value!r}")
    return table[value]


def _name_of(table, value):
    for k, v in table.items():
        if v == value:
            return k
    raise ValueError(f"unknown value {value}")


cdef class BitplaneIndexParams:
    """
    Parameters to build a bit-plane IVF-RaBitQ index for range search.

    A bit-plane index stores the RaBitQ codes of every vector (a
    ``bits_per_dim``-bit code per dimension of the randomly rotated residual
    to its IVF list centroid) most significant bits first, split into code
    levels: level ``k`` holds the next ``level_bits[k]`` bits of every
    dimension, and levels ``0..k`` together are a valid shorter code with its
    own correction factors. A range search scans level 0 of the probed
    lists, reads further levels only for the pairs a shorter code cannot
    decide, and reads the vector itself (the index's rows, see
    :py:func:`update_rows`) only for the pairs no code level decides.

    Every parameter left as None keeps the library default.

    Parameters
    ----------
    n_lists : int, default = 1024
        The number of inverted lists (clusters).
    metric : str, default = "sqeuclidean"
        One of "sqeuclidean", "inner_product" or "cosine" (``1 - cos``;
        vectors are normalized before clustering and quantization).
    bits_per_dim : int, default = 6
        The number of code bits per dimension, in [1, 8].
    level_bits : sequence of int, default = 2-bit levels
        The bits of every code level, most significant first, summing to
        ``bits_per_dim`` (the default needs an even ``bits_per_dim``). Level
        0, the scanned level, has 1, 2 or 4 bits; later levels 1 to 4 bits.
    level0_factors : str, default = "float32"
        Storage type of the level-0 correction factors, "float32" (16 bytes
        per row) or "float16" (8 bytes per row; the bounds stay rigorous).
    refine_records : str, default = "aligned"
        The padding of the records of the refine levels (the levels after
        the first, which store one record of codes and factors per row):
        "aligned" (a multiple of 32 bytes, the sector the device reads: the
        fastest reads) or "packed" (a multiple of 16 bytes: almost no memory
        over the codes and factors, slightly slower reads). With 2-bit
        levels and 65 to 128 dimensions a record takes 64 bytes aligned and
        48 bytes packed. With the refine levels in pinned host memory aligned
        records search fastest and packed ones slightly slower; with every
        level in device memory the layout does not change the search speed
        (within 1%).
    kmeans_n_iters : int, default = 20
        The number of iterations searching for k-means centers.
    kmeans_type : str, default = "balanced"
        The k-means flavour: "balanced" (lists of equal sizes) or "lloyd"
        (centers that follow the clusters: on clustered data each answer lies
        in fewer lists, at the price of list-size skew).
    max_train_points_per_cluster : int, default = 256
        The number of vectors per cluster used to train the k-means centers.
    rotation : str, default = "haar"
        "haar" (a Haar-random orthogonal matrix, for which the failure
        probabilities of a search hold) or "fht_kac" (a fast Hadamard
        transform with Kac's walk: cheaper, not Haar distributed).
    fast_quantize : bool, default = True
        Quantize every vector with one pre-estimated scaling factor; False
        searches a scaling factor per vector (slightly tighter codes).
    seed : int, default = 12345
        Seed of the random rotation.
    device_levels : int, default = 0
        The number of leading code levels kept in device memory (0: all);
        the others go to pinned host memory. Level 0 is always in device
        memory.
    id_map : str, default = "device"
        Placement of the position to dataset index map (4 bytes per row),
        "device" or "host".
    batch_size : int, default = 65536
        The number of rows encoded per batch of the build.
    row_file_path : str or os.PathLike, default = None
        When set, the build also writes the dataset to this file in the
        index's order (see :py:class:`RowFile`): a cuvs-bench binary file
        (``.fbin`` for float32 rows, ``.f16bin`` for float16 rows) with a
        header of two uint32 values (rows, dim), whose row ``p`` is the
        dataset row at position ``p``. Attach it with
        ``RowFile(path, offset=8, order="index")``. A host dataset is read
        in order, as :py:func:`reorder_rows` reads its input, with the
        buffer it takes by default. The file is written before the
        index's arrays are allocated (so they do not shrink that buffer),
        and a build that fails after that leaves the complete file. It is
        written as ``path + ".tmp"``, synced and renamed, so it is either
        complete or untouched. Do not name the dataset's own file: the
        write would replace it. A host build refuses a path (or its
        ``.tmp`` name) that is the file its dataset is mapped from (the
        same device and inode); a device build cannot tell where its
        dataset came from.
    """

    def __cinit__(self):
        self.params = NULL
        check_cuvs(cuvsIvfRabitqBitplaneIndexParamsCreate(&self.params))

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(cuvsIvfRabitqBitplaneIndexParamsDestroy(self.params))

    def __init__(self, *,
                 n_lists=None,
                 metric=None,
                 bits_per_dim=None,
                 level_bits=None,
                 level0_factors=None,
                 refine_records=None,
                 kmeans_n_iters=None,
                 kmeans_type=None,
                 max_train_points_per_cluster=None,
                 rotation=None,
                 fast_quantize=None,
                 seed=None,
                 device_levels=None,
                 id_map=None,
                 batch_size=None,
                 row_file_path=None):
        cdef uint32_t k
        if n_lists is not None:
            self.params.n_lists = n_lists
        if metric is not None:
            self.params.metric = <cuvsDistanceType>DISTANCE_TYPES[metric]
        if bits_per_dim is not None:
            self.params.bits_per_dim = bits_per_dim
        if level_bits is not None:
            level_bits = [int(b) for b in level_bits]
            if len(level_bits) > CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS:
                raise ValueError(
                    f"at most {CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS} levels")
            self.params.n_levels = len(level_bits)
            for k in range(self.params.n_levels):
                self.params.level_bits[k] = level_bits[k]
        if level0_factors is not None:
            self.params.level0_factors = \
                <cuvsIvfRabitqBitplaneFactorDtype><int>_choice(
                    _FACTOR_DTYPES, level0_factors, "level0_factors")
        if refine_records is not None:
            self.params.refine_records = \
                <cuvsIvfRabitqBitplaneRecordLayout><int>_choice(
                    _RECORD_LAYOUTS, refine_records, "refine_records")
        if kmeans_n_iters is not None:
            self.params.kmeans_n_iters = kmeans_n_iters
        if kmeans_type is not None:
            self.params.kmeans_type = <cuvsKMeansType><int>_choice(
                _KMEANS_TYPES, kmeans_type, "kmeans_type")
        if max_train_points_per_cluster is not None:
            self.params.max_train_points_per_cluster = \
                max_train_points_per_cluster
        if rotation is not None:
            self.params.rotation = <cuvsIvfRabitqBitplaneRotation><int>_choice(
                _ROTATIONS, rotation, "rotation")
        if fast_quantize is not None:
            self.params.fast_quantize = fast_quantize
        if seed is not None:
            self.params.seed = seed
        if device_levels is not None:
            self.params.device_levels = device_levels
        if id_map is not None:
            self.params.id_map = <cuvsIvfRabitqBitplanePlacement><int>_choice(
                _PLACEMENTS, id_map, "id_map")
        if batch_size is not None:
            self.params.batch_size = batch_size
        if row_file_path is not None:
            self._row_file_path = os.fsencode(row_file_path)
            self.params.row_file_path = self._row_file_path

    def get_handle(self):
        return <size_t> self.params

    @property
    def n_lists(self):
        return self.params.n_lists

    @property
    def metric(self):
        return DISTANCE_NAMES[self.params.metric]

    @property
    def bits_per_dim(self):
        return self.params.bits_per_dim

    @property
    def level_bits(self):
        """ The level schedule (an empty list: 2-bit levels). """
        return [self.params.level_bits[k]
                for k in range(self.params.n_levels)]

    @property
    def level0_factors(self):
        return _name_of(_FACTOR_DTYPES, self.params.level0_factors)

    @property
    def refine_records(self):
        return _name_of(_RECORD_LAYOUTS, self.params.refine_records)

    @property
    def kmeans_n_iters(self):
        return self.params.kmeans_n_iters

    @property
    def kmeans_type(self):
        return _name_of(_KMEANS_TYPES, self.params.kmeans_type)

    @property
    def max_train_points_per_cluster(self):
        return self.params.max_train_points_per_cluster

    @property
    def rotation(self):
        return _name_of(_ROTATIONS, self.params.rotation)

    @property
    def fast_quantize(self):
        return self.params.fast_quantize

    @property
    def seed(self):
        return self.params.seed

    @property
    def device_levels(self):
        return self.params.device_levels

    @property
    def id_map(self):
        return _name_of(_PLACEMENTS, self.params.id_map)

    @property
    def batch_size(self):
        return self.params.batch_size

    @property
    def row_file_path(self):
        if self._row_file_path is None:
            return None
        return os.fsdecode(self._row_file_path)


cdef class RangeSearchParams:
    """
    Parameters of a bit-plane IVF-RaBitQ range search.

    Every (query, row) pair of a probed list is decided in code levels, then
    by an exact comparison with the index's row for the pairs no code level
    decides. With a Haar rotation, a code level decides a given pair on the
    wrong side of the radius with probability at most
    ``failure_probability / n_levels`` per decision side (over the rotation
    drawn at build time).

    Every parameter left as None keeps the library default.

    Parameters
    ----------
    failure_probability : float, default = 1e-5
        Failure probability per pair and per decision side, split over the
        code levels.
    exact : bool, default = False
        Compare every pair accepted by a code level with its row: every
        returned pair is then within the radius, and the distances are
        computed from the rows (otherwise they are code estimates).
    band_capacity : int, default = 0
        Capacity per query of the buffers of undecided pairs between the
        levels (0: automatic). Queries that overflow them are searched
        again with larger buffers.
    max_batch : int, default = 0
        The most queries planned and scanned at once (0: automatic). The
        answer does not depend on it.
    capacity_hint : int, default = 0
        Pairs reserved for the first search pass (0: a default from the
        number of queries). It does not change the result. Not used with
        ``max_k``.
    kernel : str, default = "auto"
        The kernel of the level-0 scan, "auto", "dp4a" or "mma" (the answer
        is the same). "auto": chosen per list by the number of the batch's
        queries probing it: dp4a up to 4 queries, 16-query tensor-core groups
        up to 16, 32-query groups above when the batch has more than 16
        queries (the tensor cores on sm_80 and newer, while their query block
        fits in shared memory). An explicit kernel or group applies to every
        list.
    scan_group_size : int, default = 0
        Queries per work group of the level-0 scan: 1, 2, 4 or 8 for
        "dp4a"; 16, 32 or 64 for "mma". 0: chosen per list with the
        automatic kernel (see above), from the batch size with an explicit
        kernel.
    max_k : int, default = 0
        At most ``max_k`` pairs per query (0: no cap). A query with more
        pairs gets a row of any ``max_k`` of them (not the nearest, and not
        necessarily the same ones from one call to the next), sorted by
        index; rows of at most ``max_k`` pairs are the uncapped answer.
    select : str, default = "any"
        Which pairs a capped row holds: "any" ``max_k`` of them, or the
        ``max_k`` "best": the smallest distances (the largest similarities
        for "inner_product"), ties broken by the smaller index, sorted from
        the best (every row is then sorted that way, also without a cap).
        The best are ranked by exact distances: with "best" the returned
        pairs are compared with their rows, as with ``exact``; under a cap,
        the pairs that cannot rank among a query's best by their code-level
        bounds take no row read. ``exact`` does not cover this pruning: a
        pruned pair is never compared with its row, and a failed bound can
        change which pairs rank among the best (the probability of a wrong
        best row grows with the pairs a query holds before the exact level,
        not with ``max_k``). A query whose pruning dropped one of its best
        pairs is searched again without pruning. Every row is ranked by exact
        distances only without a cap, or with an index of one code level.
    exact_totals : bool, default = False
        With ``max_k`` and select "any": decide every candidate of a query,
        so that its count in the ``total_neighbors`` output of
        :py:func:`range_search` is exact. When False, a query that holds
        ``max_k`` decided pairs after a code level stops there (no further
        reads for it); its row is still ``max_k`` pairs within the radius,
        and its count is a lower bound of at least ``max_k``. With select
        "best" and a cap: True prunes only accepted pairs that cannot rank
        among the best (exact counts); False also prunes undecided ones, and
        a query that loses one has a lower-bound count and is truncated.
    exact_regroup : bool, default = False
        Regroup the exact level's pairs by row, so that the pairs of one row
        are decided close together. When False, a search takes the plain
        exact level (no regroup launch and no regroup workspace; the
        estimate's ``regroup_bytes`` is 0). It applies with rows in device
        memory, select "any", no ``max_k`` and batches of at least 64
        queries, as one cooperative kernel launch per batch. Enable it when
        one search at a time runs on the device: it pays at large radii
        (1.045-1.18x faster at about 10,000 neighbors per query with batches
        of 128 and 1,024 queries; not measured with batches of 64); when
        several searches share the device, it may cost about 1-2% at small
        radii (within the noise of that measurement). The answer is the same
        either way.
    """

    def __cinit__(self):
        self.params = NULL
        check_cuvs(cuvsIvfRabitqBitplaneRangeSearchParamsCreate(&self.params))

    def __dealloc__(self):
        if self.params != NULL:
            check_cuvs(
                cuvsIvfRabitqBitplaneRangeSearchParamsDestroy(self.params))

    def __init__(self, *,
                 failure_probability=None,
                 exact=None,
                 band_capacity=None,
                 max_batch=None,
                 capacity_hint=None,
                 kernel=None,
                 scan_group_size=None,
                 max_k=None,
                 select=None,
                 exact_totals=None,
                 exact_regroup=None):
        if failure_probability is not None:
            self.params.failure_probability = failure_probability
        if exact is not None:
            self.params.exact = exact
        if band_capacity is not None:
            self.params.band_capacity = band_capacity
        if max_batch is not None:
            self.params.max_batch = max_batch
        if capacity_hint is not None:
            self.params.capacity_hint = capacity_hint
        if kernel is not None:
            self.params.kernel = <cuvsIvfRabitqBitplaneScanKernel><int>_choice(
                _SCAN_KERNELS, kernel, "kernel")
        if scan_group_size is not None:
            self.params.scan_group_size = scan_group_size
        if max_k is not None:
            self.params.max_k = max_k
        if select is not None:
            self.params.select = <cuvsRangeSelect><int>_choice(
                _RANGE_SELECTS, select, "select")
        if exact_totals is not None:
            self.params.exact_totals = True if exact_totals else False
        if exact_regroup is not None:
            self.params.exact_regroup = True if exact_regroup else False

    def get_handle(self):
        return <size_t> self.params

    @property
    def failure_probability(self):
        return self.params.failure_probability

    @property
    def exact(self):
        return self.params.exact

    @property
    def band_capacity(self):
        return self.params.band_capacity

    @property
    def max_batch(self):
        return self.params.max_batch

    @property
    def capacity_hint(self):
        return self.params.capacity_hint

    @property
    def kernel(self):
        return _name_of(_SCAN_KERNELS, self.params.kernel)

    @property
    def scan_group_size(self):
        return self.params.scan_group_size

    @property
    def max_k(self):
        return self.params.max_k

    @property
    def select(self):
        return _name_of(_RANGE_SELECTS, self.params.select)

    @property
    def exact_totals(self):
        return self.params.exact_totals

    @property
    def exact_regroup(self):
        return self.params.exact_regroup


class RowFile:
    """
    A file holding the rows of a bit-plane index, for :py:func:`update_rows`.

    The file holds the dataset rows the index was built from, raw,
    row-major, in build order or in the index's order (``order``), with the
    index's dtype: ``size * dim`` contiguous elements from byte ``offset``
    on. The file may hold other data before and after them, so an index
    built from a range of rows of a larger file reads them in place (rows
    ``[r0, r0 + n)`` of a ``.fbin`` or ``.f16bin`` file with a header of two
    uint32 values start at ``offset = 8 + r0 * dim * itemsize``). When
    attached, the file must hold at least ``offset + size * dim * itemsize``
    bytes, and the rows the build sampled must match their hashes at their
    records (16 rows and two order witnesses), which catches most wrong
    offsets, dtypes and row permutations, and every file in the wrong order.

    Parameters
    ----------
    path : str, bytes or os.PathLike
        The file. It is opened when attached; the path is never written
        into a saved index.
    offset : int, default = 0
        Byte offset of the first row (a multiple of the element size).
    io_mode : str, default = "buffered"
        How a search gets the rows: "buffered" reads the rows it needs
        through the page cache, "direct" bypasses the page cache (O_DIRECT,
        where the file system supports it), and "pinned" reads the whole
        range into pinned host memory the index owns when the file is
        attached (and then reads nothing from the file). Every mode gives
        the same answers; they trade RAM for latency and its
        predictability. "pinned" holds every row in pinned RAM, so a search
        takes as long cold as warm. "buffered" holds what the page cache
        keeps (reclaimable, shared with other processes): rows that later
        queries need again come from RAM, so a warm cache is much faster
        than a cold one, and every row read costs one more copy. "direct"
        holds nothing: every row comes from the drive, cold or warm. With
        "buffered", every reader thread reads through a descriptor of its
        own on the same file (opened together on the reader's first buffered
        read, through ``/proc/self/fd``, or by path with an inode check where
        ``/proc`` is not mounted, with ``O_NOATIME`` where permitted), so
        that the threads do not contend on one open file: the file is open
        up to ``io_threads`` more times while it is attached (fewer near the
        process's limit of open descriptors or where a reopen fails, the
        other threads then sharing the reader's descriptor; none with one
        thread).
    order : str, default = "dataset"
        The order of the rows in the file: "dataset" (row ``i`` is the
        dataset's row ``i``) or "index" (row ``p`` is the row at the index's
        position ``p``, as :py:func:`build_bitplane` with ``row_file_path``
        and :py:func:`reorder_rows` write it). Both orders give the same
        answers. The positions go list by list, so in the index's order the
        rows of a list are contiguous and a search reads fewer pages (on
        Deep-100M with 192-byte rows, 2-bit levels and batches of 128
        queries, about 2x fewer); :py:func:`row_positions` finds the rows of
        dataset ids in such a file.
    io_threads : int, default = 0
        The most threads (each with one read in flight) that read the rows
        of one search call (with "pinned": the rows of the attach): the
        searching thread and io_threads - 1 threads of the file's reader,
        kept with the file and shared by concurrent searches; 0 picks four
        times the hardware threads, between 16 and 64.
    """

    def __init__(self, path, offset=0, io_mode="buffered", order="dataset",
                 io_threads=0):
        _choice(_IO_MODES, io_mode, "io_mode")
        _choice(_ROW_ORDERS, order, "order")
        self.path = os.fspath(path)
        self.offset = int(offset)
        self.io_mode = io_mode
        self.order = order
        self.io_threads = int(io_threads)

    def __repr__(self):
        return (f"RowFile(path={self.path!r}, offset={self.offset}, "
                f"io_mode={self.io_mode!r}, order={self.order!r}, "
                f"io_threads={self.io_threads})")


class LevelFile:
    """
    A file holding the refine levels of a bit-plane index (see
    :py:func:`write_level_file`, :py:func:`update_levels` and
    :py:func:`load_bitplane`).

    The file holds every refine level (levels 1, 2, ...) of one index, byte
    for byte the records the index keeps in memory (see ``refine_records``
    of :py:class:`BitplaneIndexParams`): a 4 KiB header, then each level's
    array in level order (whole 4 KiB blocks of records, in position
    order). No record straddles a block, so a refine level reads one 4 KiB
    page for each record it needs.

    The levels are placed in level order: levels ``[0, device_levels)`` in
    device memory, the next ``host_levels`` in pinned host memory (read from
    the file when it is attached), and the rest read from the file while
    searching. A level file is a capacity option, not a speed option: use it
    when the refine levels do not fit in host RAM. Refine-level reads are
    not pruned, so a search reads far more from the drive. On Deep-100M with
    2-bit levels (batches of 128 queries, rows read "direct" in the index's
    order) a level file read "direct" ran at 0.26-0.28x the speed of pinned
    levels uncapped and 0.06x for best-k 100, limited by the drive's reads
    per second and bandwidth; read "buffered" from a warm page cache it ran
    at 0.67-0.86x. It frees the pinned host memory of the levels it serves
    (12.8 GB there). ``host_levels`` makes it a middle tier: the leading
    refine levels stay in pinned host memory and only the later ones,
    which see fewer pairs, are read from the drive.

    Building and loading: the build keeps every level in memory, the levels
    past ``device_levels`` in pinned host memory (see
    :py:func:`memory_estimate`), so the build host must be able to pin
    them. Write the level file there (:py:func:`write_level_file`) and the
    index (:py:func:`save_bitplane`); a search host that cannot pin the
    levels loads the index with ``load_bitplane(path, levels=LevelFile(...))``,
    which allocates only its ``host_levels``.

    Parameters
    ----------
    path : str, bytes or os.PathLike
        The file. It is opened when attached; the path is never written
        into a saved index.
    io_mode : str, default = "buffered"
        How the levels on the file are read while searching: "buffered"
        (through the page cache) or "direct" (O_DIRECT, where the file system
        supports it); a search reads the records of each such refine level's
        undecided pairs from the file. Every placement gives the same
        answers. With "buffered", every reader thread reads through a
        descriptor of its own on the file, as a :py:class:`RowFile`'s do.
    io_threads : int, default = 0
        The most threads (each with one read in flight) that read the
        records of one refine level of a search: the searching thread and
        io_threads - 1 threads of the file's reader, kept with the file and
        shared by concurrent searches (and the threads that read the
        ``host_levels`` when the file is attached); 0 picks four times the
        hardware threads, between 16 and 64.
    host_levels : int, default = 0
        The number of refine levels after ``device_levels`` kept in pinned
        host memory, at most the index's refine levels after
        ``device_levels``: they are read from the file into it when it is
        attached (once, with O_DIRECT where the file system supports it, so
        that they do not fill the page cache), and the levels after them are
        read from the file while searching, by ``io_mode``. 0 reads every
        refine level from the file while searching; all of them keep every
        refine level in pinned host memory, and the file is closed once
        they are read.
    """

    def __init__(self, path, io_mode="buffered", io_threads=0,
                 host_levels=0):
        _choice(_LEVEL_IO_MODES, io_mode, "io_mode")
        if int(host_levels) < 0:
            raise ValueError("host_levels must not be negative")
        self.path = os.fspath(path)
        self.io_mode = io_mode
        self.io_threads = int(io_threads)
        self.host_levels = int(host_levels)

    def __repr__(self):
        return (f"LevelFile(path={self.path!r}, io_mode={self.io_mode!r}, "
                f"io_threads={self.io_threads}, "
                f"host_levels={self.host_levels})")


cdef class BitplaneIndex:
    """
    A bit-plane IVF-RaBitQ index (see :py:class:`BitplaneIndexParams`).

    The index does not own the rows its exact level reads: they are
    attached with :py:func:`update_rows` (a build from device memory
    attaches its dataset), are referenced by the index while attached, and
    are not saved. The index owns its arrays and may outlive the resources
    it was built or loaded with; it keeps a reference to them only so that
    their stream, on which its device arrays are freed, stays valid while
    it lives (a stream passed as ``Resources(stream=...)`` remains the
    caller's to keep alive).

    Searches of one index may run at once from several threads, each with
    its own resources; building, loading or attaching rows must not run
    while it is searched.
    """

    cdef cuvsIvfRabitqBitplaneIndex_t index
    cdef bool trained
    cdef object _rows
    cdef object _resources

    def __cinit__(self):
        self.trained = False
        self._rows = None
        self._resources = None
        self.index = NULL
        check_cuvs(cuvsIvfRabitqBitplaneIndexCreate(&self.index))

    def __dealloc__(self):
        if self.index != NULL:
            check_cuvs(cuvsIvfRabitqBitplaneIndexDestroy(self.index))

    @property
    def trained(self):
        return self.trained

    def __repr__(self):
        if not self.trained:
            return "BitplaneIndex(empty)"
        return (f"BitplaneIndex(metric={self.metric!r}, size={self.size}, "
                f"dim={self.dim}, n_lists={self.n_lists}, "
                f"level_bits={self.level_bits}, dtype={self.dtype})")

    def _check_trained(self):
        if not self.trained:
            raise ValueError("Index needs to be built or loaded first.")

    def __len__(self):
        return self.size

    @property
    def size(self):
        """ The number of indexed rows. """
        self._check_trained()
        cdef int64_t size = 0
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetSize(self.index, &size))
        return size

    @property
    def dim(self):
        """ The dimensionality of the rows. """
        self._check_trained()
        cdef int64_t dim = 0
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetDim(self.index, &dim))
        return dim

    @property
    def n_lists(self):
        """ The number of inverted lists. """
        self._check_trained()
        cdef int64_t n_lists = 0
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetNLists(self.index, &n_lists))
        return n_lists

    @property
    def metric(self):
        """ The distance metric. """
        self._check_trained()
        cdef cuvsDistanceType metric
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetMetric(self.index, &metric))
        return DISTANCE_NAMES[metric]

    @property
    def dtype(self):
        """ The dtype of the rows (float32 or float16). """
        self._check_trained()
        cdef cydlpack.DLDataType dtype
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetDtype(self.index, &dtype))
        return np.dtype(np.float16 if dtype.bits == 16 else np.float32)

    @property
    def level_bits(self):
        """ The bits of every code level, most significant first. """
        self._check_trained()
        cdef uint32_t n_levels = 0
        cdef uint32_t bits[CUVS_IVF_RABITQ_BITPLANE_MAX_LEVELS]
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetLevelBits(
            self.index, &n_levels, bits))
        return [bits[k] for k in range(n_levels)]

    @property
    def device_levels(self):
        """ The number of leading code levels in device memory. """
        self._check_trained()
        cdef uint32_t device_levels = 0
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetPlacement(
            self.index, &device_levels, NULL, NULL))
        return device_levels

    @property
    def host_levels(self):
        """
        The number of refine levels after ``device_levels`` in pinned host
        memory: all of them as built or loaded without a level file, the
        attached :py:class:`LevelFile`'s ``host_levels`` with one (the levels
        after them are read from the file), and 0 before an index loaded
        without them is attached.
        """
        self._check_trained()
        cdef uint32_t host_levels = 0
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetPlacement(
            self.index, NULL, &host_levels, NULL))
        return host_levels

    @property
    def id_map(self):
        """ Placement of the position to dataset index map. """
        self._check_trained()
        cdef cuvsIvfRabitqBitplanePlacement id_map
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetPlacement(
            self.index, NULL, NULL, &id_map))
        return _name_of(_PLACEMENTS, id_map)

    @property
    def refine_records(self):
        """ The padding of the refine levels' records. """
        self._check_trained()
        cdef cuvsIvfRabitqBitplaneRecordLayout refine_records
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetRefineRecordLayout(
            self.index, &refine_records))
        return _name_of(_RECORD_LAYOUTS, refine_records)

    @property
    def has_rows(self):
        """ Whether rows are attached (in memory or as a file). """
        self._check_trained()
        cdef bool has_rows = False
        check_cuvs(cuvsIvfRabitqBitplaneIndexHasRows(self.index, &has_rows))
        return has_rows

    @property
    def rows_order(self):
        """ The order of the attached rows, "dataset" or "index". """
        self._check_trained()
        cdef cuvsIvfRabitqBitplaneRowOrder order
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetRowsOrder(self.index, &order))
        return _name_of(_ROW_ORDERS, order)

    @property
    def pinned_bytes(self):
        """
        Bytes of pinned host memory the index holds: the ``host_levels``
        refine levels after ``device_levels`` (and 4 KiB for their alignment),
        a host id map, the rows of a "pinned" row file (not the staging pools
        of row and level files).
        """
        self._check_trained()
        cdef uint64_t pinned_bytes = 0
        check_cuvs(cuvsIvfRabitqBitplaneIndexGetPinnedBytes(
            self.index, &pinned_bytes))
        return pinned_bytes


def _check_rows_array(x):
    """ A float32 or float16 matrix on the device or on the host. """
    x_ai = wrap_array(x)
    _check_input_array(x_ai, [np.dtype('float32'), np.dtype('float16')])
    if len(x_ai.shape) != 2:
        raise ValueError("expected a matrix of shape (n_rows, dim)")
    return x_ai


@auto_sync_resources
def build_bitplane(BitplaneIndexParams index_params not None, dataset,
                   resources=None):
    """
    Build a bit-plane IVF-RaBitQ index for range search.

    A dataset in device memory is also attached as the index's rows, and
    the index keeps a reference to it. A dataset in host memory (a numpy
    array, for example a memory map) is streamed in batches and no rows
    are attached: attach them with :py:func:`update_rows` before searching.
    Row ``i`` of the dataset has index ``i``.

    Parameters
    ----------
    index_params : :py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndexParams`
    dataset : CUDA array interface compliant matrix or a host array,
        shape (n_samples, dim). Supported dtype [float32, float16]
    {resources_docstring}

    Returns
    -------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> params = ivf_rabitq.BitplaneIndexParams(n_lists=64)
    >>> index = ivf_rabitq.build_bitplane(params, dataset)
    >>> index.level_bits
    [2, 2, 2]
    >>> index.has_rows
    True
    """
    dataset_ai = _check_rows_array(dataset)

    cdef BitplaneIndex idx = BitplaneIndex()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef cydlpack.DLManagedTensor* dataset_dl = cydlpack.dlpack_c(dataset_ai)
    try:
        with cuda_interruptible():
            check_cuvs(cuvsIvfRabitqBitplaneBuild(
                res,
                index_params.params,
                dataset_dl,
                idx.index
            ))
    finally:
        dataset_dl.deleter(dataset_dl)
    idx.trained = True
    idx._resources = resources
    if dataset_ai.from_cai:
        idx._rows = dataset
    return idx


@auto_sync_resources
def update_rows(BitplaneIndex index not None, rows, order=None,
                resources=None):
    """
    Attach the rows the exact level of a range search reads.

    The rows are the dataset the index was built from, in dataset order or
    in the index's order, with the index's dtype: a device array, a host
    array the device can access (pinned memory, e.g. from
    ``cupyx.empty_pinned``), or a :py:class:`RowFile`. Arrays are referenced
    by the index (not copied) while attached; they replace any rows attached
    before. They are checked as a row file's are: the rows the build sampled
    must match their hashes at their records in ``order``, so an array in
    the other order is rejected (this copies at most 18 rows to the host and
    synchronizes; a search does no checks).

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    rows : CUDA array interface compliant matrix, pinned host array, or
        :py:class:`RowFile`
    order : Optional str
        The order of an array's rows: "dataset" (the default) or "index"
        (see :py:class:`RowFile`); a :py:class:`RowFile` has its own.
    {resources_docstring}

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> params = ivf_rabitq.BitplaneIndexParams(n_lists=64)
    >>> index = ivf_rabitq.build_bitplane(params, cp.asnumpy(dataset))
    >>> index.has_rows
    False
    >>> ivf_rabitq.update_rows(index, dataset)
    >>> index.has_rows
    True
    >>> # or from a file of raw rows, read into pinned memory when attached
    >>> import os, tempfile
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = os.path.join(tmp, "rows.bin")
    ...     cp.asnumpy(dataset).tofile(path)
    ...     ivf_rabitq.update_rows(
    ...         index, ivf_rabitq.RowFile(path, io_mode="pinned"))
    """
    index._check_trained()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef string c_path
    cdef cydlpack.DLManagedTensor* rows_dl = NULL
    cdef cuvsIvfRabitqBitplaneRowOrder c_order
    if isinstance(rows, RowFile):
        if order is not None:
            raise ValueError("a RowFile has its own order")
        c_path = os.fsencode(rows.path)
        check_cuvs(cuvsIvfRabitqBitplaneUpdateRowsFromFile(
            res, index.index, c_path.c_str(), <uint64_t>rows.offset,
            <cuvsIvfRabitqBitplaneIoMode><int>_IO_MODES[rows.io_mode],
            <cuvsIvfRabitqBitplaneRowOrder><int>_ROW_ORDERS[rows.order],
            <uint32_t>rows.io_threads))
        index._rows = None
        return
    c_order = <cuvsIvfRabitqBitplaneRowOrder><int>_choice(
        _ROW_ORDERS, "dataset" if order is None else order, "order")
    rows_ai = _check_rows_array(rows)
    rows_dl = cydlpack.dlpack_c(rows_ai)
    try:
        check_cuvs(cuvsIvfRabitqBitplaneUpdateRows(
            res, index.index, rows_dl, c_order))
    finally:
        rows_dl.deleter(rows_dl)
    index._rows = rows


@auto_sync_resources
def reorder_rows(BitplaneIndex index not None, rows, out_path,
                 buffer_bytes=0, resources=None):
    """
    Write the rows of a dataset-order row file in the index's order.

    The rows of ``rows`` (a :py:class:`RowFile` in "dataset" order, checked
    against the build's fingerprint) go to ``out_path`` as a cuvs-bench
    binary file: a header of two uint32 values (rows, dim), then the rows of
    positions 0, 1, ... (what :py:func:`build_bitplane` writes with
    ``row_file_path``). Attach it with
    ``RowFile(out_path, offset=8, order="index")``. ``out_path`` is written
    as ``out_path + ".tmp"``, synced and renamed, so it is either complete
    or untouched. An ``out_path`` that would replace or truncate the input
    (``out_path`` or ``out_path + ".tmp"`` is the input file: the same
    device and inode, also through a link) is refused before anything is
    written.

    The output is assembled in a host buffer, one range of positions at a
    time, and the input is read in order once per range, 64 MiB at a time
    (through the page cache with ``io_mode="buffered"``, with O_DIRECT
    otherwise). On top of the buffer: the 64 MiB input block and a host
    copy of the id map's inverse (8 bytes per row). An index with refine
    levels in pinned host memory leaves that much less for the default
    buffer.

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
        The index built from the rows.
    rows : py:class:`RowFile`
        The dataset-order row file.
    out_path : str, bytes or os.PathLike
        The file to write.
    buffer_bytes : int, default = 0
        Bytes of the output buffer (at least one row, at most all of them;
        each halving doubles the passes over the input); 0: a quarter of the
        host memory available at the call, at least 256 MiB and at most a
        quarter of the host's memory.
    {resources_docstring}

    Examples
    --------
    >>> import os, tempfile
    >>> import numpy as np
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = np.random.random_sample((10000, 64)).astype(np.float32)
    >>> index = ivf_rabitq.build_bitplane(
    ...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     path = os.path.join(tmp, "rows.bin")
    ...     dataset.tofile(path)
    ...     ordered = os.path.join(tmp, "rows.index.fbin")
    ...     ivf_rabitq.reorder_rows(
    ...         index, ivf_rabitq.RowFile(path), ordered)
    ...     ivf_rabitq.update_rows(index, ivf_rabitq.RowFile(
    ...         ordered, offset=8, io_mode="pinned", order="index"))
    >>> index.rows_order
    'index'
    """
    index._check_trained()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef string c_path
    cdef string c_out = os.fsencode(out_path)
    if not isinstance(rows, RowFile):
        raise TypeError("rows must be a RowFile")
    if rows.order != "dataset":
        raise ValueError("reorder_rows reads a file in dataset order")
    c_path = os.fsencode(rows.path)
    check_cuvs(cuvsIvfRabitqBitplaneReorderRows(
        res, index.index, c_path.c_str(), <uint64_t>rows.offset,
        <cuvsIvfRabitqBitplaneIoMode><int>_IO_MODES[rows.io_mode],
        <uint32_t>rows.io_threads, c_out.c_str(), <uint64_t>buffer_bytes))


@auto_sync_resources
@auto_convert_output
def row_positions(BitplaneIndex index not None, ids, positions=None,
                  resources=None):
    """
    The index positions of dataset ids: where their rows are in a row file
    in the index's order.

    ``positions[i]`` is the position whose dataset row is ``ids[i]``, or -1
    if ``ids[i]`` is not in the index. One pass over the id map (after a
    sort of ``ids``).

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    ids : CUDA array interface compliant int64 vector, shape (n,)
        Dataset ids.
    positions : Optional CUDA array interface compliant int64 vector,
        shape (n,): the output, allocated when not given.
    {resources_docstring}

    Returns
    -------
    positions : int64 device vector, shape (n,)

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> index = ivf_rabitq.build_bitplane(
    ...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
    >>> ids = cp.asarray([0, 1, 10000], dtype=cp.int64)
    >>> positions = cp.asarray(ivf_rabitq.row_positions(index, ids))
    >>> int(positions[2])
    -1
    """
    index._check_trained()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef cydlpack.DLManagedTensor* ids_dl = NULL
    cdef cydlpack.DLManagedTensor* pos_dl = NULL
    if not hasattr(ids, "__cuda_array_interface__"):
        raise ValueError("ids must be a device array")
    ids_ai = wrap_array(ids)
    _check_input_array(ids_ai, [np.dtype('int64')])
    if len(ids_ai.shape) != 1:
        raise ValueError("ids must be a vector")
    n = ids_ai.shape[0]
    if positions is None:
        positions = device_ndarray.empty((n,), dtype=np.int64)
    if not hasattr(positions, "__cuda_array_interface__"):
        raise ValueError("positions must be a device array")
    pos_ai = wrap_array(positions)
    _check_input_array(pos_ai, [np.dtype('int64')])
    if len(pos_ai.shape) != 1 or pos_ai.shape[0] != n:
        raise ValueError("positions must hold one position per id")
    ids_dl = cydlpack.dlpack_c(ids_ai)
    try:
        pos_dl = cydlpack.dlpack_c(pos_ai)
        try:
            check_cuvs(cuvsIvfRabitqBitplaneRowPositions(
                res, index.index, ids_dl, pos_dl))
        finally:
            pos_dl.deleter(pos_dl)
    finally:
        ids_dl.deleter(ids_dl)
    return positions


@auto_sync_resources
def update_levels(BitplaneIndex index not None, levels, resources=None):
    """
    Attach a level file: of the refine levels past ``device_levels``, its
    ``host_levels`` are read from it into pinned host memory and the others
    are read from it while searching (see :py:class:`LevelFile`).

    The file is opened read-only and checked before the index changes: its
    header must describe this index (its shape, level schedule and record
    layout, and the level-0 codes of sampled positions, which tell the build
    apart), and sampled records of every level past ``device_levels`` must
    match the header's hashes. The index then drops the levels it held past
    ``device_levels`` (its pinned levels and an attached level file),
    allocates pinned host memory for exactly the ``host_levels`` levels and
    reads them into it (if the allocation or the read fails the levels are
    dropped, and a search fails until a later attach); the pinned peak is
    the larger of the old and the new levels, not their sum. Before each
    refine level on the file, a search gathers the records of the level's
    undecided pairs from it (and synchronizes its stream to do so). Levels
    in device memory stay there. Every placement gives the same answers.

    It must not run while a search of the index runs: synchronize the
    streams of the index's searches first.

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    levels : py:class:`LevelFile`
    {resources_docstring}
    """
    index._check_trained()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef string c_path
    cdef cuvsIvfRabitqBitplaneLevelFile lf
    if not isinstance(levels, LevelFile):
        raise TypeError("levels must be a LevelFile")
    c_path = os.fsencode(levels.path)
    lf.path = c_path.c_str()
    lf.io_mode = <cuvsIvfRabitqBitplaneIoMode><int>_LEVEL_IO_MODES[
        levels.io_mode]
    lf.io_threads = levels.io_threads
    lf.host_levels = levels.host_levels
    check_cuvs(cuvsIvfRabitqBitplaneUpdateLevels(res, index.index, &lf))


@auto_sync_resources
def write_level_file(BitplaneIndex index not None, path, resources=None):
    """
    Write the refine levels of an index to a level file (see
    :py:class:`LevelFile`).

    Every refine level is written, so the file serves any
    ``device_levels``. The levels must be in memory (device or pinned host
    memory, not on a level file). ``path`` is written as ``path + ".tmp"``,
    synced and renamed, so it is either complete or untouched.

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    path : str, bytes or os.PathLike
        The file to write.
    {resources_docstring}

    Examples
    --------
    >>> import os, tempfile
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> params = ivf_rabitq.BitplaneIndexParams(n_lists=64, device_levels=1)
    >>> index = ivf_rabitq.build_bitplane(params, dataset)
    >>> with tempfile.TemporaryDirectory() as tmp:
    ...     index_path = os.path.join(tmp, "index.bin")
    ...     level_path = os.path.join(tmp, "levels.bin")
    ...     ivf_rabitq.write_level_file(index, level_path)
    ...     ivf_rabitq.save_bitplane(index_path, index)
    ...     loaded = ivf_rabitq.load_bitplane(
    ...         index_path,
    ...         levels=ivf_rabitq.LevelFile(level_path, host_levels=1))
    >>> loaded.host_levels
    1
    >>> loaded.pinned_bytes > 0
    True
    """
    index._check_trained()
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef string c_path = os.fsencode(path)
    check_cuvs(cuvsIvfRabitqBitplaneWriteLevelFile(
        res, index.index, c_path.c_str()))


@auto_sync_resources
@auto_convert_output
def range_search(RangeSearchParams search_params not None,
                 BitplaneIndex index not None,
                 queries,
                 radius,
                 *,
                 probe_margins=None,
                 filter=None,
                 calibration=None,
                 total_neighbors=None,
                 status=None,
                 resources=None):
    """
    Find, for every query, every indexed vector within the query's radius.

    The distance must be at most the radius for the "sqeuclidean" and
    "cosine" metrics, and the similarity at least the radius for
    "inner_product". Without probe margins, the certified probe rule scans
    exactly the lists that can hold a vector within the radius; with them,
    the lists within the margins (see :py:func:`calibrate_range`). Code
    decisions follow ``search_params.failure_probability``; with
    ``search_params.exact`` every returned pair is within the radius. The
    result is a CSR matrix: the pairs of query ``q`` are
    ``indices[row_offsets[q]:row_offsets[q + 1]]`` (sorted by increasing
    index, or from the best with ``search_params.select`` "best") and the
    matching ``distances``. With ``search_params.max_k``, a
    row holds at most ``max_k`` pairs. The index must have rows attached.

    Parameters
    ----------
    search_params : py:class:`cuvs.neighbors.ivf_rabitq.RangeSearchParams`
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    queries : CUDA array interface compliant matrix shape (n_queries, dim)
        Supported dtype [float32]
    radius : float, or array of float32 shape (n_queries,)
        One radius for all queries, or one per query.
    probe_margins : Optional array of float32 shape (n_queries,) or (1,)
        Probe margins, e.g. from
        :py:func:`cuvs.neighbors.range_calibration.compute_probe_margins`
        (default None: the certified probe rule).
    filter : Optional cuvs.neighbors.cuvsFilter can be used to filter
        neighbors based on a given bitset. (default None)
    calibration : Optional
        py:class:`cuvs.neighbors.range_calibration.RangeCalibration` of this
        index (see :py:func:`calibrate_range`): its probe margins for the
        radii are computed here, instead of passing ``probe_margins``.
    total_neighbors : Optional CUDA array interface compliant vector shape
        (n_queries,), dtype int64. If supplied, the number of pairs of every
        query is written here in place, also beyond ``search_params.max_k``
        (a row was truncated when its count exceeds its length): exact, or,
        for a truncated query without ``search_params.exact_totals``, a
        lower bound of at least ``max_k``.
    status : Optional CUDA array interface compliant vector shape
        (n_queries,), dtype uint8. If supplied, the final status of every
        query is written here in place: ``RANGE_COMPLETE``, or
        ``RANGE_TRUNCATED`` when its row of ``search_params.max_k`` pairs
        may not hold all of its pairs (``truncated = status ==
        RANGE_TRUNCATED``). Without ``search_params.exact_totals``, a query
        that stopped deciding its candidates with ``max_k`` pairs is
        truncated with a count of ``max_k``: the status tells it from a
        complete row of ``max_k`` pairs.
    {resources_docstring}

    Returns
    -------
    distances : device array of float32, shape (n_pairs,)
    indices : device array of int64, shape (n_pairs,)
    row_offsets : device array of int64, shape (n_queries + 1,)

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> index = ivf_rabitq.build_bitplane(
    ...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
    >>> queries = dataset[:10]
    >>> distances, indices, row_offsets = ivf_rabitq.range_search(
    ...     ivf_rabitq.RangeSearchParams(exact=True), index, queries, 6.0)
    >>> offsets = cp.asnumpy(cp.asarray(row_offsets))
    >>> neighbors_of_query_0 = cp.asarray(indices)[offsets[0]:offsets[1]]
    >>> bool((neighbors_of_query_0 == 0).any())
    True
    >>> # at most 5 pairs per query, with every query's exact count and status
    >>> totals = cp.empty(10, dtype=cp.int64)
    >>> status = cp.empty(10, dtype=cp.uint8)
    >>> distances, indices, row_offsets = ivf_rabitq.range_search(
    ...     ivf_rabitq.RangeSearchParams(exact=True, max_k=5,
    ...                                  exact_totals=True),
    ...     index, queries, 6.0, total_neighbors=totals, status=status)
    >>> truncated = status == ivf_rabitq.RANGE_TRUNCATED
    >>> bool((totals[truncated] > 5).all())
    True
    >>> # the 5 nearest pairs within the radius, sorted from the nearest
    >>> distances, indices, row_offsets = ivf_rabitq.range_search(
    ...     ivf_rabitq.RangeSearchParams(max_k=5, select="best"), index,
    ...     queries, 6.0)
    """
    index._check_trained()

    queries_cai = wrap_array(queries)
    _check_input_array(queries_cai, [np.dtype('float32')])
    cdef int64_t n_queries = queries_cai.shape[0]
    radius, radius_ai = _radius_vector(radius)
    if radius_ai.shape[0] not in (1, n_queries):
        raise ValueError("radius must hold one radius, or one per query")
    if calibration is not None:
        if probe_margins is not None:
            raise ValueError("pass either calibration or probe_margins")
        # a bit-plane calibration uses the gap rule (no list spreads)
        probe_margins = compute_probe_margins(calibration, radius,
                                              resources=resources)
    margins_ai = None
    if probe_margins is not None:
        probe_margins, margins_ai = _device_float_vector(probe_margins,
                                                         "probe_margins")
        if margins_ai.shape[0] not in (1, n_queries):
            raise ValueError(
                "probe_margins must hold one margin, or one per query")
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
    cdef cydlpack.DLManagedTensor* totals_dl = NULL
    cdef cydlpack.DLManagedTensor* status_dl = NULL
    if margins_ai is not None:
        margins_dl = cydlpack.dlpack_c(margins_ai)
    if totals_ai is not None:
        totals_dl = cydlpack.dlpack_c(totals_ai)
    if status_ai is not None:
        status_dl = cydlpack.dlpack_c(status_ai)
    try:
        check_cuvs(cuvsRangeResultCreate(&result))
        with cuda_interruptible():
            check_cuvs(cuvsIvfRabitqBitplaneRangeSearchAlloc(
                res,
                search_params.params,
                index.index,
                queries_dl,
                radius_dl,
                margins_dl,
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
        if totals_dl != NULL:
            totals_dl.deleter(totals_dl)
        if status_dl != NULL:
            status_dl.deleter(status_dl)

    return (distances, indices, row_offsets)


@auto_sync_resources
def calibrate_range(BitplaneIndex index not None, queries, radii, *,
                    ground_truth, coverage=0.995, alpha=0.008,
                    resources=None):
    """
    Calibrate the probe margins of the index for range search.

    For each radius, the margin is chosen so that the probed lists hold at
    least ``coverage`` of each tuning query's matches, for all but a share
    ``alpha`` of queries distributed like the tuning queries (split-conformal
    rule).

    Parameters
    ----------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    queries : CUDA array interface compliant matrix shape (n_queries, dim)
        Tuning queries (float32), distributed like the queries the index
        will be searched with.
    radii : sequence of float
        The calibration radii (1 to 32), spanning the radii of the searches.
    ground_truth : tuple (distances, indices, row_offsets)
        The exact matches of the tuning queries at a radius at least as
        loose as every calibration radius, in the form
        :py:func:`range_search` returns (for example from
        :py:func:`cuvs.neighbors.ivf_flat.range_search` over every list).
    coverage : float, default = 0.995
        Share of each tuning query's matches the probed lists must hold.
    alpha : float, default = 0.008
        Share of tuning queries allowed below that coverage.
    {resources_docstring}

    Returns
    -------
    calibration : py:class:`cuvs.neighbors.range_calibration.RangeCalibration`

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_flat, ivf_rabitq, range_calibration
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> index = ivf_rabitq.build_bitplane(
    ...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
    >>> tuning = cp.random.random_sample((300, 64), dtype=cp.float32)
    >>> exact_index = ivf_flat.build(ivf_flat.IndexParams(n_lists=1), dataset)
    >>> gt = ivf_flat.range_search(
    ...     ivf_flat.RangeSearchParams(), exact_index, tuning, 7.0)
    >>> cal = ivf_rabitq.calibrate_range(
    ...     index, tuning, [6.0, 7.0], ground_truth=gt)
    >>> ivf_rabitq.is_calibration_of(cal, index)
    True
    >>> queries = cp.random.random_sample((10, 64), dtype=cp.float32)
    >>> radii = cp.full(10, 6.5, dtype=cp.float32)
    >>> margins = range_calibration.compute_probe_margins(cal, radii)
    >>> distances, indices, row_offsets = ivf_rabitq.range_search(
    ...     ivf_rabitq.RangeSearchParams(), index, queries, radii,
    ...     probe_margins=margins)
    >>> same = ivf_rabitq.range_search(
    ...     ivf_rabitq.RangeSearchParams(), index, queries, radii,
    ...     calibration=cal)
    """
    index._check_trained()
    queries_cai = wrap_array(queries)
    _check_input_array(queries_cai, [np.dtype('float32')])
    radii_np = np.ascontiguousarray(
        np.asarray(radii, dtype=np.float32).ravel())

    gt = []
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
        for i in range(3):
            gt_dl[i] = cydlpack.dlpack_c(gt[i][1])
        check_cuvs(cuvsRangeCalibrationParamsCreate(&params))
        params.radii = <const float*><uintptr_t>radii_np.ctypes.data
        params.n_radii = radii_np.shape[0]
        params.coverage = coverage
        params.alpha = alpha
        with cuda_interruptible():
            check_cuvs(cuvsIvfRabitqBitplaneCalibrateRange(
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
                      BitplaneIndex index not None,
                      resources=None):
    """
    Whether a calibration was computed for this index (same metric, number
    of lists, dimension and centroids), or is a uniform calibration of its
    metric.

    Parameters
    ----------
    calibration : py:class:`cuvs.neighbors.range_calibration.RangeCalibration`
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    {resources_docstring}

    Returns
    -------
    bool
    """
    index._check_trained()
    cdef bool out = False
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    check_cuvs(cuvsIvfRabitqBitplaneIsCalibrationOf(
        res, calibration.calibration, index.index, &out))
    return out


@auto_sync_resources
def save_bitplane(filename, BitplaneIndex index not None, resources=None):
    """
    Saves a bit-plane index to a file. The attached rows are not saved.

    An index whose refine levels past ``device_levels`` are not in memory
    (some of them read from a level file, or dropped by a failed attach) is
    refused before anything is written: attach the level file with every
    refine level in ``host_levels`` first.

    Parameters
    ----------
    filename : str, bytes or os.PathLike
        Name of the file.
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    {resources_docstring}

    Examples
    --------
    >>> import cupy as cp
    >>> from cuvs.neighbors import ivf_rabitq
    >>> dataset = cp.random.random_sample((10000, 64), dtype=cp.float32)
    >>> index = ivf_rabitq.build_bitplane(
    ...     ivf_rabitq.BitplaneIndexParams(n_lists=64), dataset)
    >>> ivf_rabitq.save_bitplane("my_bitplane_index.bin", index)
    >>> loaded = ivf_rabitq.load_bitplane("my_bitplane_index.bin")
    >>> loaded.has_rows
    False
    >>> ivf_rabitq.update_rows(loaded, dataset)
    """
    index._check_trained()
    cdef string c_filename = os.fsencode(os.fspath(filename))
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    check_cuvs(cuvsIvfRabitqBitplaneSerialize(res, c_filename.c_str(),
                                              index.index))


@auto_sync_resources
def load_bitplane(filename, device_levels=None, id_map=None, levels=None,
                  resources=None):
    """
    Loads a bit-plane index from a file written by :py:func:`save_bitplane`.

    The index has no rows: attach them with :py:func:`update_rows` before
    searching. With ``levels``, the refine levels past ``device_levels``
    come from that level file instead of the index file: the index
    allocates no memory for them, and the file is attached and checked as
    :py:func:`update_levels` does (its ``host_levels`` are read from it into
    pinned host memory, at most the refine levels after the
    ``device_levels`` used here). A host that cannot pin the refine levels
    loads an index this way.

    Parameters
    ----------
    filename : str, bytes or os.PathLike
        Name of the file.
    device_levels : Optional int
        The number of leading code levels to keep in device memory (0: all;
        the others in pinned host memory). Default: as saved.
    id_map : Optional str
        Placement of the id map, "device" or "host". Default: as saved.
    levels : Optional :py:class:`LevelFile`
        The level file of the index's refine levels past ``device_levels``
        (there must be at least one). Default: the levels come from the
        index file.
    {resources_docstring}

    Returns
    -------
    index : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndex`
    """
    cdef BitplaneIndex idx = BitplaneIndex()
    cdef string c_filename = os.fsencode(os.fspath(filename))
    cdef cuvsResources_t res = <cuvsResources_t>resources.get_c_obj()
    cdef uint32_t c_levels = 0
    cdef cuvsIvfRabitqBitplanePlacement c_id_map = \
        CUVS_IVF_RABITQ_BITPLANE_PLACEMENT_DEVICE
    cdef const uint32_t* levels_ptr = NULL
    cdef const cuvsIvfRabitqBitplanePlacement* id_map_ptr = NULL
    cdef cuvsIvfRabitqBitplaneLevelFile lf
    cdef const cuvsIvfRabitqBitplaneLevelFile* lf_ptr = NULL
    cdef string c_level_path
    if levels is not None:
        if not isinstance(levels, LevelFile):
            raise TypeError("levels must be a LevelFile")
        c_level_path = os.fsencode(levels.path)
        lf.path = c_level_path.c_str()
        lf.io_mode = <cuvsIvfRabitqBitplaneIoMode><int>_LEVEL_IO_MODES[
            levels.io_mode]
        lf.io_threads = levels.io_threads
        lf.host_levels = levels.host_levels
        lf_ptr = &lf
    if device_levels is not None:
        c_levels = device_levels
        levels_ptr = &c_levels
    if id_map is not None:
        c_id_map = <cuvsIvfRabitqBitplanePlacement><int>_choice(
            _PLACEMENTS, id_map, "id_map")
        id_map_ptr = &c_id_map
    check_cuvs(cuvsIvfRabitqBitplaneDeserializeWithPlacement(
        res, c_filename.c_str(), levels_ptr, id_map_ptr, lf_ptr, idx.index))
    idx.trained = True
    idx._resources = resources
    return idx


def memory_estimate(BitplaneIndexParams index_params not None, n_rows, dim,
                    dtype=np.float16, RangeSearchParams search_params=None,
                    n_queries=None, host_levels=None):
    """
    The memory a bit-plane index takes, and optionally the device workspace
    of a range search.

    Parameters
    ----------
    index_params : py:class:`cuvs.neighbors.ivf_rabitq.BitplaneIndexParams`
    n_rows : int
        The number of rows (at most 2**31 - 1, as for a build).
    dim : int
        The dimensionality.
    dtype : numpy dtype, default = float16
        The dtype of the rows.
    search_params : Optional
        py:class:`cuvs.neighbors.ivf_rabitq.RangeSearchParams`: also
        estimate the device workspace of one internal batch of a search.
    n_queries : Optional int
        Queries per search call (required with ``search_params``).
    host_levels : Optional int
        The refine levels after ``device_levels`` in pinned host memory, the
        others on a level file (see :py:class:`LevelFile`). Default: all of
        them in pinned host memory, as built.

    Returns
    -------
    estimate : dict
        - ``levels``: one dict per code level, with ``bits``,
          ``code_bytes``, ``factor_bytes``, ``padding_bytes`` (for the
          levels after the first, the rest of their records: the padding of
          every record and the tails of the 4 KiB blocks; 0 for level 0),
          ``record_bytes`` (bytes per row: the codes for level 0, the record
          for later levels) and ``placement`` ("device", "host" for pinned
          host memory, or "file" for a level file).
        - ``device_bytes``, ``host_bytes`` and ``file_bytes``: the index,
          with the record padding (``file_bytes``: the levels read from a
          level file).
        - ``row_bytes``: the rows, wherever they are attached.
        - ``search``: None, or a dict of ``batch``, ``group``,
          ``band_bytes``, ``plan_bytes``, ``query_bytes``, ``regroup_bytes``
          (the exact level's pairs regrouped by row, with ``exact_regroup``,
          an uncapped ``any`` and batches of at least 64 queries; rows in
          device memory and no CUDA graph capture assumed), ``total_bytes``
          (the sum of the above) and ``owning_bytes`` (the owning form's
          outputs, not in ``total_bytes``: those of its first search and of
          one later search of the queries searched again, for 4 GiB of free
          workspace; further later searches can hold more, so size the
          workspace with headroom).

    Examples
    --------
    >>> from cuvs.neighbors import ivf_rabitq
    >>> params = ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2])
    >>> estimate = ivf_rabitq.memory_estimate(params, 10**6, 128)
    >>> [level["code_bytes"] for level in estimate["levels"]]
    [32000000, 32000000, 32000000]
    >>> [level["record_bytes"] for level in estimate["levels"]]
    [32, 64, 64]
    >>> [level["padding_bytes"] for level in estimate["levels"]]
    [0, 16000000, 16000000]
    >>> packed = ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2],
    ...                                         refine_records="packed")
    >>> estimate = ivf_rabitq.memory_estimate(packed, 10**6, 128)
    >>> [level["record_bytes"] for level in estimate["levels"]]
    [32, 48, 48]
    >>> estimate["row_bytes"]
    256000000
    >>> split = ivf_rabitq.BitplaneIndexParams(level_bits=[2, 2, 2],
    ...                                        device_levels=1)
    >>> estimate = ivf_rabitq.memory_estimate(split, 10**6, 128,
    ...                                       host_levels=1)
    >>> [level["placement"] for level in estimate["levels"]]
    ['device', 'host', 'file']
    >>> estimate["file_bytes"]
    64000000
    """
    cdef cuvsIvfRabitqBitplaneMemory m
    cdef cuvsIvfRabitqBitplaneRangeSearchParams_t sp = NULL
    cdef int64_t c_queries = 0
    cdef uint32_t c_host = 0
    cdef const uint32_t* host_ptr = NULL
    if search_params is not None:
        if n_queries is None:
            raise ValueError("n_queries is required with search_params")
        sp = search_params.params
        c_queries = n_queries
    if host_levels is not None:
        if int(host_levels) < 0:
            raise ValueError("host_levels must not be negative")
        c_host = host_levels
        host_ptr = &c_host
    check_cuvs(cuvsIvfRabitqBitplaneEstimateMemory(
        index_params.params, n_rows, dim, np.dtype(dtype).itemsize, host_ptr,
        sp, c_queries, &m))
    levels = [{"bits": m.level_bits[k],
               "code_bytes": m.level_code_bytes[k],
               "factor_bytes": m.level_factor_bytes[k],
               "padding_bytes": m.level_padding_bytes[k],
               "record_bytes": m.level_record_bytes[k],
               "placement": _LEVEL_PLACEMENTS[m.level_placement[k]]}
              for k in range(m.n_levels)]
    search = None
    if m.has_search:
        search = {"batch": m.search.batch,
                  "group": m.search.group,
                  "band_bytes": m.search.band_bytes,
                  "plan_bytes": m.search.plan_bytes,
                  "query_bytes": m.search.query_bytes,
                  "regroup_bytes": m.search.regroup_bytes,
                  "total_bytes": m.search.total_bytes,
                  "owning_bytes": m.search.owning_bytes}
    return {"levels": levels,
            "device_bytes": m.device_bytes,
            "host_bytes": m.host_bytes,
            "file_bytes": m.file_bytes,
            "row_bytes": m.row_bytes,
            "search": search}
