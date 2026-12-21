/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <raft/core/error.hpp>

#include <cmath>
#include <cstdint>

namespace cuvs::neighbors::ivf_rabitq::detail::bitplane {

/**
 * Regularized incomplete beta function I_x(a, b), x in (0, 1).
 *
 * Uses the continued fraction of DLMF 8.17.22 (https://dlmf.nist.gov/8.17.E22):
 *
 *   I_x(a, b) = x^a (1 - x)^b / (a B(a, b)) * 1 / (1 + d_1 / (1 + d_2 / (1 + ...))),
 *   d_{2m}     =  m (b - m) x / ((a + 2m - 1)(a + 2m)),
 *   d_{2m + 1} = -(a + m)(a + b + m) x / ((a + 2m)(a + 2m + 1)),
 *
 * evaluated forward with the modified Lentz algorithm (Lentz, Appl. Opt. 15, 1976; Thompson and
 * Barnett, J. Comput. Phys. 64, 1986). The fraction converges quickly for
 * x < (a + 1) / (a + b + 2); larger x use the symmetry I_x(a, b) = 1 - I_{1 - x}(b, a)
 * (DLMF 8.17.4).
 */
inline auto regularized_incomplete_beta(double a, double b, double x) -> double
{
  if (x <= 0.0) { return 0.0; }
  if (x >= 1.0) { return 1.0; }
  if (x > (a + 1.0) / (a + b + 2.0)) { return 1.0 - regularized_incomplete_beta(b, a, 1.0 - x); }
  constexpr double kTiny  = 1e-300;
  constexpr double kTol   = 1e-15;
  constexpr int kMaxTerms = 20000;
  // the denominator T = 1 + d_1 / (1 + d_2 / (1 + ...)), by modified Lentz
  double value = 1.0;
  double c     = 1.0;
  double d     = 0.0;
  for (int j = 1; j <= kMaxTerms; j++) {
    const double m  = static_cast<double>(j / 2);
    const double dj = (j % 2 == 0)
                        ? m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m))
                        : -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
    d               = 1.0 + dj * d;
    if (std::fabs(d) < kTiny) { d = kTiny; }
    c = 1.0 + dj / c;
    if (std::fabs(c) < kTiny) { c = kTiny; }
    d                  = 1.0 / d;
    const double delta = c * d;
    value *= delta;
    if (std::fabs(delta - 1.0) < kTol) { break; }
  }
  const double log_prefactor = a * std::log(x) + b * std::log1p(-x) -
                               (std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b)) - std::log(a);
  return std::exp(log_prefactor) / value;
}

/**
 * P(sqrt(D - 1) z > eps0) for z one coordinate of a uniform unit vector in R^(D - 1).
 *
 * z^2 follows Beta(1/2, (D - 2) / 2), so the tail is 0.5 * I_{1 - a^2}((D - 2) / 2, 1 / 2) with
 * a = eps0 / sqrt(D - 1). This is the one-sided probability, over a Haar-random rotation, that the
 * RaBitQ estimate of a pair errs by more than eps0 times its bound term.
 */
inline auto failure_probability(double eps0, int64_t dim) -> double
{
  RAFT_EXPECTS(dim >= 3, "range failure probability: the code dimensionality must be at least 3");
  if (!(eps0 > 0.0)) { return 0.5; }
  const double a = eps0 / std::sqrt(static_cast<double>(dim - 1));
  if (a >= 1.0) { return 0.0; }
  return 0.5 * regularized_incomplete_beta(0.5 * static_cast<double>(dim - 2), 0.5, 1.0 - a * a);
}

/** The smallest eps0 (rounded up to 1e-3) whose one-sided failure probability is <= probability. */
inline auto error_multiplier(double probability, int64_t dim) -> double
{
  RAFT_EXPECTS(probability > 0.0 && probability < 0.5,
               "range failure probability must be in (0, 0.5)");
  RAFT_EXPECTS(dim >= 3, "range failure probability: the code dimensionality must be at least 3");
  double lo = 0.0;
  double hi = std::sqrt(static_cast<double>(dim - 1));
  for (int it = 0; it < 100; it++) {
    const double mid = 0.5 * (lo + hi);
    if (failure_probability(mid, dim) > probability) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  double eps0 = std::ceil(hi * 1000.0) / 1000.0;
  while (failure_probability(eps0, dim) > probability) {
    eps0 += 1e-3;
  }
  return eps0;
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail::bitplane
