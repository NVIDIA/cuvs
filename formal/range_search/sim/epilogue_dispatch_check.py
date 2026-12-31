# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exhaustive check of the level-0 scan's epilogue dispatch (scan_planner.hpp: plan_mma_epilogue;
search_kernels.cuh: scan_epilogue_one<MaxPerLane, E>; bitplane_scan.cu: launch_mma).

For every search shape (level-0 bits 1..4, groups 16 / 32 / 64, padded dimensions 64..2048 by 64,
fp32 or fp16 factors, filter, exact, refine_accepted) and every decision outcome (decide returns -1,
0 or +1; a filtered pair kept or not), the specialized epilogue the table picks (any / exact) puts the
pair in the same output (none, accepted with its distance, undecided, check) as the general one, and
the epilogue's `extra` inputs agree (e_fr = e_fa = 0 exactly when load_factors0 reads fp32 factors).
Also: a specialized epilogue is never picked for a group or level-0 width without instances, nor for a
padded dimension outside mma_scan_padded_dims (launch_mma_padded's RAFT_FAIL is unreachable).
"""

import itertools
import sys

PADDED_DIMS = (128, 256, 768)  # mma_scan_padded_dims


def plan(bits, group, pd, fp32, filtered, exact, refine):
    """plan_mma_epilogue."""
    spec = (
        bits == 2
        and group in (16, 32)
        and pd in PADDED_DIMS
        and fp32
        and not filtered
        and not refine
    )
    if not spec:
        return "general"
    return "exact" if exact else "any"


def general(dcs, filtered, keep, refine, exact):
    """scan_epilogue_one, E = general (the body every other shape takes)."""
    if dcs < 0:
        return "none"
    if filtered and not keep:
        return "none"
    if dcs > 0 and refine:
        return "undecided"
    if dcs > 0:
        return "check" if exact else "accepted"
    if dcs == 0:
        return "undecided"
    return "none"


def special(e, dcs):
    """scan_epilogue_one, E = any or exact."""
    if dcs < 0:
        return "none"
    if e == "any":
        return "accepted" if dcs > 0 else "undecided"
    return "check" if dcs > 0 else "undecided"


def main():
    """Enumerate every shape and outcome."""
    shapes = checked = bad = 0
    for bits, group, pd, fp32, filtered, exact, refine in itertools.product(
        (1, 2, 3, 4),
        (16, 32, 64),
        range(64, 2049, 64),
        (True, False),
        (True, False),
        (True, False),
        (True, False),
    ):
        shapes += 1
        e = plan(bits, group, pd, fp32, filtered, exact, refine)
        if e == "general":
            continue
        # launch_mma: only NB == 2 with NT in {2, 4} has specialized instances; padded dims listed
        if not (bits == 2 and group in (16, 32) and pd in PADDED_DIMS):
            bad += 1
        # load_factors0 with fp32 factors: e_fr = e_fa = 0, as the specialized instances pass
        if not fp32:
            bad += 1
        for dcs, keep in itertools.product((-1, 0, 1), (True, False)):
            checked += 1
            if general(dcs, filtered, keep, refine, exact) != special(e, dcs):
                bad += 1
            # `exact` never accepts (warp_accept skipped), `any` never checks (kch append skipped)
            out = special(e, dcs)
            if (e == "exact" and out == "accepted") or (
                e == "any" and out == "check"
            ):
                bad += 1
    print(
        f"{shapes} search shapes, {checked} specialized outcomes compared, {bad} failures"
    )
    print("RESULT:", "PASS" if bad == 0 else "FAIL")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
