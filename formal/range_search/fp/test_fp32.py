# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Self-test of fp32.py against numpy's binary32 rounding (nearest-even) and IEEE sqrt."""

import math
import random
import sys
from fractions import Fraction as F
import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from fp32 import round32, round64, sqrt64

rng = random.Random(1)
bad = 0
for i in range(200000):
    x = rng.uniform(-1, 1) * 2.0 ** rng.randint(-160, 130)
    r = round32(F(x))
    ref = np.float32(x)  # numpy: correctly rounded nearest-even from double
    if math.isinf(ref):
        ok = r in (float("inf"), float("-inf"))
    else:
        ok = r == F(float(ref))
    lo, hi = round32(F(x), "d"), round32(F(x), "u")
    if not (isinstance(lo, float) or isinstance(hi, float)):
        ok = ok and lo <= F(x) <= hi and (hi - lo == 0 or round32(lo) == lo)
    bad += not ok
for i in range(20000):
    x = abs(rng.uniform(0, 1) * 2.0 ** rng.randint(-1000, 1000))
    bad += sqrt64(F(x)) != F(math.sqrt(x))
    y = rng.uniform(-1, 1) * 2.0 ** rng.randint(-1000, 1000)
    bad += round64(F(x) + F(y)) != F(x + y)
print("mismatches:", bad)
sys.exit(1 if bad else 0)
