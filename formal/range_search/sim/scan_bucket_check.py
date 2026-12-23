# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check of the bit-plane level-0 scan buckets (scan_planner.hpp, probe_plan.cuh / .cu).

Transcribed from scan_planner.hpp (plan_scan_kernel's automatic rule, plan_params, plan_batch),
probe_plan.cuh (max_list_groups, checked_unit_capacity), probe_plan.cu (plan_buckets::of / qpu_of,
plan_scan's per-bucket unit counts and offsets, materialize's placement after the earlier buckets,
with its capacity guard), bitplane_scan.cu (launch_scan_nb: bucket 0, then each further bucket)
and search_kernels.cuh / scan_mma.cuh (first_unit, nu = max(0, min(n_units[bucket], capacity -
u0)), the grid's split).

B1: the launches scan every unit exactly once, and the units cover every (list, probing query,
    row tile) exactly once, in groups of the list's bucket.
B2: the plan's units fit the unit capacity: the code's, max_list_groups(b) * (ceil(rows / rpu) +
    n_lists) (bucket k's lists are probed by at most bucket_above[k] queries, the last bucket's by
    b), and the looser bucket-0 sizing.
B3: first_unit equals a loop over the earlier buckets for every launch bucket (0, 1, 2).
    The parameters are the automatic rule's (dp4a group; 16 above 4; 32 above 16) or any chain
    checked_unit_capacity accepts.
B4: ceil(b / dp4a_group(b)) does not decrease in b (b = 1 .. 100,000).
B5: groups(b) = max_list_groups(plan_params(plan_scan_kernel(b))) does not decrease in b and
    equals cdiv(b, g(b)), g(b) the last bucket's group, which does not decrease and is constant
    from 33 queries on, for the automatic rule and every explicit kernel and group, with and without
    the tensor cores and the shared-memory fits (b = 1 .. 100,000; esbmc/plan_groups_exhaustive.c
    checks the same facts over every configuration up to plan_batch's cap). And plan_batch's loop
    returns an m with groups(m) * per_grp <= INT32_MAX (random per_grp and starting m).
Plus mutations that must be caught.
"""

import random
import sys

K_DP4A, K_MMA16 = 4, 16


def dp4a_group(n):
    """Return the automatic rule's dp4a group for a batch of n queries."""
    return 1 if n <= 1 else 2 if n <= 2 else 4 if n <= 4 else 8


def choose(n, fits16=True, fits32=True, mma_ok=True):
    """plan_scan_kernel, automatic: (group, [(qpu, above), ...])."""
    g = dp4a_group(n)
    buckets = []
    if mma_ok and n > K_DP4A and fits16:
        buckets.append((16, K_DP4A))
        if n > K_MMA16 and fits32:
            buckets.append((32, K_MMA16))
    return g, buckets


def random_chain(rng, n):
    """Return parameters checked_unit_capacity accepts, as the plan tests pass.

    A group, then up to two further buckets with non-decreasing groups and increasing thresholds.
    """
    g = rng.choice([1, 2, 4, 8, 16])
    buckets = []
    prev_q, prev_a = g, -1
    for _ in range(rng.randint(0, 2)):
        q = rng.choice([v for v in (1, 2, 4, 8, 16, 32, 64) if v >= prev_q])
        a = rng.randint(prev_a + 1, max(prev_a + 1, n))
        buckets.append((q, a))
        prev_q, prev_a = q, a
    return g, buckets


def ceil_div(a, b):
    """Return ceil(a / b) for non-negative integers."""
    return (a + b - 1) // b


def max_list_groups(n, g, buckets, last_unset=False):
    """probe_plan_params::max_list_groups: the most groups of one list over the buckets.

    `last_unset` (a mutation) bounds the last bucket by its unset threshold (0) instead of n.
    """
    qpus = [g] + [q for q, _ in buckets]
    # bucket k's lists: at most uppers[k] queries
    uppers = [a for _, a in buckets] + [0 if last_unset else n]
    return max(ceil_div(min(n, uppers[k]), qpus[k]) for k in range(len(qpus)))


def bucket_of(count, buckets):
    """plan_buckets::of: the number of used further buckets whose threshold count passes."""
    return sum(1 for qpu, above in buckets if count > above)


def run_case(rng, mut=None, version="code"):
    """One batch: return a list of failures."""
    failures = []
    b = rng.randint(1, 48)
    n_lists = rng.randint(1, 12)
    rpu = 32
    sizes = [rng.randint(0, 100) for _ in range(n_lists)]
    counts = [
        rng.randint(0, b) if rng.random() < 0.8 else 0 for _ in range(n_lists)
    ]
    if rng.random() < 0.5:
        g, buckets = choose(b, rng.random() < 0.9, rng.random() < 0.8)
    else:
        g, buckets = random_chain(rng, b)
    qpus = [g] + [q for q, _ in buckets]
    # checked_unit_capacity: the chain of groups and thresholds, then the bucket-0 bound
    prev_q, prev_a = g, -1
    for q, a in buckets:
        if not (q >= prev_q and a > prev_a):
            failures.append(("bucket chain", buckets))
        prev_q, prev_a = q, a
    per_grp = ceil_div(sum(sizes), rpu) + n_lists
    if version == "code":
        groups = max_list_groups(b, g, buckets, mut == "last_bucket_threshold")
        capacity = groups * per_grp
    else:
        cap_q = qpus[-1] if mut == "capacity_with_last_group" else g
        capacity = ceil_div(b, cap_q) * per_grp
    # plan_scan: per-bucket unit counts and within-bucket offsets
    n_units = [0, 0, 0]
    offset = [0] * n_lists
    for lst in range(n_lists):
        k = bucket_of(counts[lst], buckets)
        units = ceil_div(counts[lst], qpus[k]) * ceil_div(sizes[lst], rpu)
        offset[lst] = n_units[k]
        n_units[k] += units
    total = sum(n_units)
    if total > capacity:
        failures.append(("B2 units over capacity", total, capacity))
    # materialize: unit u = sum of earlier buckets + offset within the bucket (u < capacity)
    unit = {}
    for lst in range(n_lists):
        c = counts[lst]
        if c == 0:
            continue
        k = bucket_of(c, buckets)
        qpu = qpus[k]
        tiles = ceil_div(sizes[lst], rpu)
        groups = ceil_div(c, qpu)
        first = offset[lst] + (
            0
            if mut == "placement_without_earlier_buckets"
            else sum(n_units[:k])
        )
        for j in range(groups * tiles):
            u = first + j
            if u < capacity:
                tile, group = j % tiles, j // tiles
                if u in unit:
                    failures.append(("unit written twice", u))
                unit[u] = (lst, tile, group * qpu, qpu)
    # launches: bucket 0 with the dp4a group, then each further bucket
    scanned = []
    for bucket in range(1 + len(buckets)):
        loop_u0 = sum(n_units[:bucket])
        u0 = (n_units[0] if bucket > 0 else 0) + (
            n_units[1] if bucket > 1 else 0
        )
        if mut == "first_unit_one_bucket":
            u0 = n_units[0] if bucket > 0 else 0
        if u0 != loop_u0:
            failures.append(("B3 first_unit", bucket, u0, loop_u0))
        nu = max(0, min(n_units[bucket], capacity - u0))
        grid = rng.randint(1, 5)
        per = ceil_div(nu, grid)
        for blk in range(grid):
            ubeg = u0 + blk * per
            uend = min(u0 + nu, ubeg + per)
            scanned.extend(range(ubeg, uend))
    if sorted(scanned) != list(range(total)):
        failures.append(("B1 units scanned", len(scanned), total))
    covered = {}
    for u in scanned:
        if u not in unit:
            failures.append(("B1 scanned an unwritten unit", u))
            continue
        lst, tile, q0, qpu = unit[u]
        for q in range(q0, min(q0 + qpu, counts[lst])):
            key = (lst, q, tile)
            covered[key] = covered.get(key, 0) + 1
    for lst in range(n_lists):
        for q in range(counts[lst]):
            for tile in range(ceil_div(sizes[lst], rpu)):
                if covered.get((lst, q, tile), 0) != 1:
                    failures.append(("B1 coverage", lst, q, tile))
    return failures


def plan_scan_kernel(kernel, group, n, pd, mma_ok, fits):
    """scan_planner.hpp plan_scan_kernel: (group, buckets); fits(g) for g in 16, 32, 64."""

    def fitting(g):
        while g > 16 and not fits(g):
            g //= 2
        return g if fits(g) else 0

    dp4a = dp4a_group(n)
    if kernel == "automatic" and group == 0:
        buckets = []
        if mma_ok and n > K_DP4A and fitting(16) == 16:
            buckets.append((16, K_DP4A))
            if n > K_MMA16 and fitting(32) == 32:
                buckets.append((32, K_MMA16))
        return dp4a, buckets
    if kernel == "automatic":
        kernel = "dp4a" if group <= 8 else "mma"
    if kernel == "mma" and not mma_ok:
        kernel = "dp4a"
        group = min(group, 8)
    if kernel == "dp4a":
        return (group if group != 0 else dp4a), []
    if group == 0:
        group = 32 if (pd >= 512 and n > 32) else 16
    g = fitting(group)
    return (g, []) if g != 0 else (8, [])


def groups_of(kernel, group, n, pd, mma_ok, fits):
    """Return groups(b) = max_list_groups(plan_params(plan_scan_kernel(b)))."""
    g, buckets = plan_scan_kernel(kernel, group, n, pd, mma_ok, fits)
    return max_list_groups(n, g, buckets), g, buckets


def plan_batch_m(m, per_grp, kernel, group, pd, mma_ok, fits):
    """scan_planner.hpp plan_batch's loop over the unit arrays."""
    int32_max = 2**31 - 1
    for _ in range(3):
        groups, g, buckets = groups_of(kernel, group, m, pd, mma_ok, fits)
        if groups <= int32_max // per_grp:
            break
        last = buckets[-1][0] if buckets else g
        m = max(1, last * (int32_max // per_grp))
    return max(1, m)


def b5():
    """B5: monotone groups(b) and the plan_batch bound; return the failures."""
    failures = []
    configs = [("automatic", 0)] + [("dp4a", gg) for gg in (0, 1, 2, 4, 8)]
    configs += [("mma", gg) for gg in (0, 16, 32, 64)] + [
        ("automatic", gg) for gg in (16, 32, 64)
    ]
    fit_sets = [set(), {16}, {16, 32}, {16, 32, 64}]
    for kernel, group in configs:
        for mma_ok in (True, False):
            for fs in fit_sets:
                for pd in (128, 512):

                    def fits(gg, fs=fs):
                        return gg in fs

                    prev = 0
                    prev_last = 0
                    for n in range(1, 100001):
                        v, g, buckets = groups_of(
                            kernel, group, n, pd, mma_ok, fits
                        )
                        last = buckets[-1][0] if buckets else g
                        bad = None
                        if v < prev:
                            bad = "B5 groups decrease"
                        # Lean HostArith.plan_bound with g = the last bucket's group: groups(b) is
                        # cdiv(b, g(b)), g does not decrease and is constant from 33 queries on
                        elif v != ceil_div(n, last):
                            bad = "B5 groups != cdiv(b, last group)"
                        elif last < prev_last or (
                            n > 33 and last != prev_last
                        ):
                            bad = "B5 last group changes"
                        if bad:
                            failures.append(
                                (bad, kernel, group, mma_ok, sorted(fs), pd, n)
                            )
                            break
                        prev, prev_last = v, last
    rng = random.Random(3)
    int32_max = 2**31 - 1
    for _ in range(20000):
        kernel, group = rng.choice(configs)
        mma_ok = rng.random() < 0.8
        fs = rng.choice(fit_sets)
        pd = rng.choice([128, 512])
        per_grp = rng.choice(
            [1, 2, 1000, 2**20, 2**24 + 2**20, 2**26 + 2**24, 2**27]
        )
        m0 = rng.choice([1, 7, 128, 1024, 65535 * 8])

        def fits(gg, fs=fs):
            return gg in fs

        m = plan_batch_m(m0, per_grp, kernel, group, pd, mma_ok, fits)
        if (
            groups_of(kernel, group, m, pd, mma_ok, fits)[0] * per_grp
            > int32_max
            and m > 1
        ):
            failures.append(("B5 plan_batch", kernel, group, per_grp, m0, m))
    return failures


def main():
    """Run the cases, the mutations and B4; exit 1 on an unexpected result."""
    trials = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
    rng = random.Random(20261219)
    bad = sum(1 for _ in range(trials) if run_case(rng))
    print(f"B1-B3 (the code's capacity): {trials} batches, {bad} failures")
    rng = random.Random(20261219)
    bad_old = sum(1 for _ in range(trials) if run_case(rng, None, "bucket0"))
    print(
        f"B1-B3 (the looser bucket-0 capacity): {trials} batches, {bad_old} failures"
    )
    bad += bad_old
    caught = {}
    for mut, ver in [
        ("capacity_with_last_group", "bucket0"),
        ("last_bucket_threshold", "code"),
        ("first_unit_one_bucket", "code"),
        ("placement_without_earlier_buckets", "code"),
    ]:
        r = random.Random(5)
        caught[mut] = sum(1 for _ in range(20000) if run_case(r, mut, ver))
        print(f"mutation {mut}: {caught[mut]}/20000 batches fail")
    b4 = 0
    prev = 0
    for n in range(1, 100001):
        v = ceil_div(n, dp4a_group(n))
        if v < prev:
            b4 += 1
        prev = v
    print(
        f"B4: ceil(b / group(b)) non-decreasing for b = 1 .. 100000: {b4} violations"
    )
    f5 = b5()
    print(
        "B5: groups(b) monotone (every configuration) and the plan_batch bound: "
        f"{len(f5)} failures"
    )
    for f in f5[:3]:
        print("  ", f)
    b4 += len(f5)
    ok = bad == 0 and b4 == 0 and all(v > 0 for v in caught.values())
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
