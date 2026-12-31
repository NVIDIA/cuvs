#
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0


###############################################################################
#                                 Utilities                                   #
###############################################################################

dtype_sizes = {
    "float": 4,
    "fp8": 1,
    "half": 2,
}


###############################################################################
#                              cuVS constraints                               #
###############################################################################


def cuvs_cagra_build(params, dims):
    valid = True
    if "graph_degree" in params and "intermediate_graph_degree" in params:
        valid = params["graph_degree"] <= params["intermediate_graph_degree"]
    if params.get("merge_algo") == "FASTENER":
        levels = params.get("fastener_levels", 2)
        root_fanout = params.get("fastener_root_fanout", 2)
        lower_fanout = params.get("fastener_lower_fanout", 3)
        leader_fraction = params.get("fastener_leader_fraction", 0.02)
        max_leaders = params.get("fastener_max_leaders", 1024)
        leaf_size = params.get("fastener_leaf_size", 256)
        leaf_degree = params.get("fastener_leaf_degree", 4)
        valid = valid and levels > 0
        valid = valid and 1 <= root_fanout <= 32
        valid = valid and 1 <= lower_fanout <= 32
        valid = valid and 0.0 < leader_fraction <= 1.0
        valid = valid and max(root_fanout, lower_fanout) <= max_leaders <= 8192
        valid = valid and 1 <= leaf_size <= 256
        valid = valid and 1 <= leaf_degree <= 8
        if valid:
            max_spill = 255 // leaf_degree
            spill = root_fanout
            if lower_fanout > 1:
                for _ in range(1, levels):
                    if spill > max_spill // lower_fanout:
                        valid = False
                        break
                    spill *= lower_fanout
            valid = valid and spill <= max_spill
    return valid


def cuvs_ivf_pq_build(params, dims):
    if "pq_dim" in params:
        return params["pq_dim"] <= dims
    return True


def cuvs_ivf_pq_search(params, build_params, k, batch_size):
    ret = True
    if "internalDistanceDtype" in params and "smemLutDtype" in params:
        ret = (
            dtype_sizes[params["smemLutDtype"]]
            <= dtype_sizes[params["internalDistanceDtype"]]
        )

    if "nlist" in build_params and "nprobe" in params:
        ret = ret and build_params["nlist"] >= params["nprobe"]
    return ret


def cuvs_cagra_search(params, build_params, k, batch_size):
    # In the range mode's top-k path, `topk` is the number of candidates.
    k = params.get("topk", k)
    if "itopk" in params:
        return params["itopk"] >= k
    return True


def range_select_valid(params):
    # `select` picks the pairs of a capped row: without a cap (max_k 0) the
    # best-k row is the uncapped answer sorted, so a grid keeps `any` there.
    return not (params.get("select") == "best" and not params.get("max_k"))


def cuvs_ivf_flat_search(params, build_params, k, batch_size):
    return range_select_valid(params)


def bitplane_levels_on_file(params, build_params):
    # A bit-plane search reads refine levels from the build's level file when
    # `host_levels` is below the refine levels past `device_levels` (the
    # levels of `level_bits`, or 2-bit levels of `bits_per_dim`; 0
    # `device_levels` keeps every level in GPU memory). A `host_levels` above
    # them fails when the search runs.
    if "host_levels" not in params:
        return False
    level_bits = build_params.get("level_bits")
    if isinstance(level_bits, str):
        n_levels = len(level_bits.split(","))
    elif level_bits:
        n_levels = len(level_bits)
    else:
        n_levels = build_params.get("bits_per_dim", 6) // 2
    device_levels = build_params.get("device_levels", 0)
    refine = n_levels - device_levels if 0 < device_levels < n_levels else 0
    return params["host_levels"] < refine


def cuvs_ivf_rabitq_bitplane_search(params, build_params, k, batch_size):
    # A non-zero level-0 scan group size belongs to one kernel (1, 2, 4 or 8
    # queries: dp4a; 16, 32 or 64: mma); 0 (chosen per list with `auto`,
    # from the batch size with an explicit kernel) is valid with every
    # kernel. `auto` with a non-zero size runs that size's kernel, the same
    # search as naming it, so only the named pair is kept. `exact_totals`
    # applies to a result cap only (max_k > 0).
    if params.get("exact_totals") and not params.get("max_k"):
        return False
    # `eta`, the decision band (the radius' units), is at least 0; 0 is the
    # search without it.
    if params.get("eta", 0) < 0:
        return False
    # `exact_regroup` applies to rows in device memory, no cap, select `any`,
    # batches of at least 64 queries and no CUDA graph (the regroup is not
    # captured); elsewhere it is the same search as without it. In open-loop
    # mode `batch_size` is the largest batch: smaller ones of fewer than 64
    # queries take the plain exact level.
    if params.get("exact_regroup"):
        max_batch = params.get("max_batch", 0)
        if (
            params.get("rows", "device") != "device"
            or params.get("max_k")
            or params.get("select", "any") != "any"
            or params.get("cuda_graph")
            or batch_size < 64
            or 0 < max_batch < 64
        ):
            return False
    # A warm run differs from the cold run only when a file is read through
    # the page cache (`buffered` rows or levels; O_DIRECT reads bypass it).
    levels_file = bitplane_levels_on_file(params, build_params)
    buffered = (
        params.get("rows") == "file"
        and params.get("io_mode", "buffered") == "buffered"
    ) or (
        levels_file and params.get("levels_io_mode", "buffered") == "buffered"
    )
    if params.get("cache") == "warm" and not buffered:
        return False
    # `levels_io_mode` applies to refine levels on the level file: one value
    # without them.
    if (
        not levels_file
        and params.get("levels_io_mode", "buffered") != "buffered"
    ):
        return False
    if not range_select_valid(params):
        return False
    if "scan_group_size" not in params:
        return True
    group = params["scan_group_size"]
    kernel = params.get("kernel", "auto")
    if group == 0:
        return True
    return (kernel == "dp4a" and group in (1, 2, 4, 8)) or (
        kernel == "mma" and group in (16, 32, 64)
    )


def cuvs_ivf_sq_search(params, build_params, k, batch_size):
    if "nlist" in build_params and "nprobe" in params:
        return build_params["nlist"] >= params["nprobe"]
    return True


###############################################################################
#                              FAISS constraints                              #
###############################################################################


def faiss_gpu_ivf_sq_search(params, build_params, k, batch_size):
    if "nlist" in build_params and "nprobe" in params:
        return build_params["nlist"] >= params["nprobe"]
    return True


def faiss_cpu_ivf_sq_search(params, build_params, k, batch_size):
    if "nlist" in build_params and "nprobe" in params:
        return build_params["nlist"] >= params["nprobe"]
    return True


def faiss_gpu_ivf_pq_build(params, dims):
    ret = True
    # M must be defined
    ret = params["M"] <= dims and dims % params["M"] == 0
    if "use_cuvs" in params and params["use_cuvs"]:
        return ret
    pq_bits = params.get("bitsPerCode", 8)
    lookup_table_size = 4
    if "useFloat16" in params and params["useFloat16"]:
        lookup_table_size = 2
    # FAISS constraint to check if lookup table fits in shared memory
    # for now hard code maximum shared memory per block to 49 kB
    # (the value for A100 and V100)
    return ret and lookup_table_size * params["M"] * (2**pq_bits) <= 49152


def faiss_gpu_ivf_pq_search(params, build_params, k, batch_size):
    ret = True
    if "nlist" in build_params and "nprobe" in params:
        ret = ret and build_params["nlist"] >= params["nprobe"]
    return ret


###############################################################################
#                              hnswlib constraints                            #
###############################################################################


def hnswlib_search(params, build_params, k, batch_size):
    if "ef" in params:
        return params["ef"] >= k


###############################################################################
#                              DiskANN constraints                            #
###############################################################################


def diskann_memory_build(params, dim):
    ret = True
    if "R" in params and "L_build" in params:
        ret = params["R"] <= params["L_build"]
    return ret


def diskann_ssd_build(params, dim):
    ret = True
    if "R" in params and "L_build" in params:
        ret = params["R"] <= params["L_build"]
    if "QD" in params:
        ret = params["QD"] <= dim
    return ret
