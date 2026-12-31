# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exact-rounding check of probe_gap's d2 with explicit fused multiply-adds.

The code (range_common.cuh): d2 = fmaf(-2, cs, fmaf(cn, cn, qsq)), E1 below.
The plain expression d2 = qsq + cn * cn - 2 * cs ("old" in the output), which a compiler may
evaluate as
  E1 = fma(-2, cs, fma(cn, cn, qsq))       (both products contracted)
  E2 = (fma(cn, cn, qsq)) - (2 cs)          (only cn * cn contracted)
  E3 = fma(-2, cs, (qsq + (cn * cn)))      (only 2 cs contracted)
  E4 = ((qsq + (cn * cn)) - (2 cs))        (no contraction: e.g. host x86 without FMA)
Checked: E1 == E2 and E3 == E4 always (2 cs is exact), so the code's form is bit-identical to
every evaluation of the plain expression that contracts cn * cn into the sum; and how often E1
differs from E4 (the host/device disagreement the explicit fmaf rules out).
"""

import random
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import add32, fma32, mul32, round32, sub32  # noqa: E402


def vec(rng, dim):
    """Return a random fp32 vector."""
    return [
        round32(rng.uniform(-1.0, 1.0) * 2.0 ** rng.randint(-3, 8))
        for _ in range(dim)
    ]


def main():
    """Run the comparison over random L2 gap inputs."""
    rng = random.Random(20261218)
    fails = diff = total = 0
    for _ in range(20000):
        dim = rng.randint(1, 64)
        q, c = vec(rng, dim), vec(rng, dim)
        qsq = cn2 = cs = 0
        for a, b in zip(q, c):
            qsq = fma32(a, a, qsq)
            cn2 = fma32(b, b, cn2)
            cs = fma32(a, b, cs)
        cn = round32(cn2**0.5) if cn2 > 0 else 0  # any fp32 norm will do here
        two_cs = mul32(2, cs)
        e1 = fma32(-2, cs, fma32(cn, cn, qsq))
        e2 = sub32(fma32(cn, cn, qsq), two_cs)
        e3 = fma32(-2, cs, add32(qsq, mul32(cn, cn)))
        e4 = sub32(add32(qsq, mul32(cn, cn)), two_cs)
        fails += (e1 != e2) + (e3 != e4)
        diff += e1 != e4
        total += 1
    print(f"{total} inputs: E1 == E2 and E3 == E4 failures: {fails}")
    print(
        f"E1 (the code) != E4 (uncontracted): {diff} ({100.0 * diff / total:.2f}%)"
    )
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
