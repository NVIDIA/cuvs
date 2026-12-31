# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact IEEE-754 binary32 / binary64 rounding on Python Fractions (no numpy needed).

round32(x, mode) returns the binary32 value (as an exact Fraction) nearest to the rational x
(mode 'n': nearest, ties to even; 'u': toward +inf; 'd': toward -inf), with gradual underflow and
overflow to +-inf (returned as float('inf')). round64 does the same for binary64.
"""

from fractions import Fraction
import math

INF = float("inf")


def _round(x, mode, mant_bits, emin, emax):
    """Round rational x to a binary format with mant_bits significand bits (incl. hidden)."""
    if not isinstance(x, Fraction):
        x = Fraction(x)
    if x == 0:
        return Fraction(0)
    neg = x < 0
    a = -x if neg else x
    # e = floor(log2(a))
    e = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** e > a:
        e -= 1
    elif Fraction(2) ** (e + 1) <= a:
        e += 1
    q = max(e, emin) - (mant_bits - 1)  # quantum exponent
    scaled = a / (Fraction(2) ** q)
    fl = scaled.numerator // scaled.denominator
    rem = scaled - fl
    # rounding of the magnitude; for negative numbers 'u'/'d' swap
    m = mode
    if neg and mode in ("u", "d"):
        m = "d" if mode == "u" else "u"
    if m == "n":
        if rem > Fraction(1, 2) or (rem == Fraction(1, 2) and fl % 2 == 1):
            fl += 1
    elif m == "u":
        if rem > 0:
            fl += 1
    elif m == "d":
        pass
    else:
        raise ValueError(mode)
    v = Fraction(fl) * (Fraction(2) ** q)
    if v >= Fraction(2) ** (emax + 1):
        if m == "d":
            v = (Fraction(2) - Fraction(2) ** (1 - mant_bits)) * Fraction(
                2
            ) ** emax
        else:
            return -INF if neg else INF
    return -v if neg else v


def round32(x, mode="n"):
    return _round(x, mode, 24, -126, 127)


def round64(x, mode="n"):
    return _round(x, mode, 53, -1022, 1023)


def f32(x):
    """A Python float that is exactly representable in binary32 (checked), as a Fraction."""
    fx = Fraction(x)
    assert round32(fx) == fx, x
    return fx


def fma32(a, b, c):
    """fmaf(a, b, c): one rounding of the exact a*b + c."""
    return round32(a * b + c)


def add32(a, b, mode="n"):
    return round32(a + b, mode)


def mul32(a, b, mode="n"):
    return round32(a * b, mode)


def sub32(a, b, mode="n"):
    return round32(a - b, mode)


def add64(a, b):
    return round64(a + b)


def mul64(a, b):
    return round64(a * b)


def sqrt64(a):
    """Correctly rounded double sqrt of a nonnegative double (exact Fraction)."""
    if a == 0:
        return Fraction(0)
    # integer sqrt at high precision, then round
    if not isinstance(a, Fraction):
        a = Fraction(a)
    ea = a.numerator.bit_length() - a.denominator.bit_length()
    scale = max(0, (240 - ea) // 2 + 1)
    n = a * (Fraction(2) ** (2 * scale))
    r = math.isqrt(n.numerator // n.denominator)
    # r / 2^scale is within 2^-scale of sqrt(a) (from below); refine the rounding decision
    lo = Fraction(r, 2**scale)
    hi = Fraction(r + 1, 2**scale)
    rlo, rhi = round64(lo), round64(hi)
    if rlo == rhi:
        return rlo
    # the rounding boundary lies between lo and hi: decide exactly by squaring the midpoint
    mid = (rlo + rhi) / 2
    return rhi if mid * mid < a else rlo


def to_float(x):
    if isinstance(x, float):
        return x
    return float(x)


U32 = Fraction(1, 2**24)
U64 = Fraction(1, 2**53)


def gamma(n, u=U32):
    nu = n * u
    return nu / (1 - nu)
