/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "distance_base.cuh"

#include <raft/core/operators.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <cuda_fp16.h>

namespace cuvs {
namespace distance {

template <typename T>
_RAFT_DEVICE inline auto half2float(T& a)
{
  if constexpr (std::is_same_v<typename std::remove_const<T>::type, half>) {
    return __half2float(a);
  } else {
    return a;
  }
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveDistanceKernel(OutputType* dist,
                                const DataType* x,
                                const DataType* y,
                                std::int64_t m,
                                std::int64_t n,
                                std::int64_t k,
                                cuvs::distance::DistanceType type,
                                bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto diff         = half2float(x[xidx]) - half2float(y[yidx]);
    acc += diff * diff;
  }
  if (type == cuvs::distance::DistanceType::L2SqrtExpanded ||
      type == cuvs::distance::DistanceType::L2SqrtUnexpanded)
    acc = raft::sqrt(acc);
  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveL1_Linf_CanberraDistanceKernel(OutputType* dist,
                                                const DataType* x,
                                                const DataType* y,
                                                std::int64_t m,
                                                std::int64_t n,
                                                std::int64_t k,
                                                cuvs::distance::DistanceType type,
                                                bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) { return; }

  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    auto diff         = (a > b) ? (a - b) : (b - a);
    if (type == cuvs::distance::DistanceType::Linf) {
      acc = raft::max(acc, diff);
    } else if (type == cuvs::distance::DistanceType::Canberra) {
      const auto add = raft::abs(a) + raft::abs(b);
      // deal with potential for 0 in denominator by
      // forcing 1/0 instead
      acc += ((add != 0) * diff / (add + (add == 0)));
    } else {
      acc += diff;
    }
  }

  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveCosineDistanceKernel(OutputType* dist,
                                      const DataType* x,
                                      const DataType* y,
                                      std::int64_t m,
                                      std::int64_t n,
                                      std::int64_t k,
                                      bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) { return; }

  OutputType acc_a  = OutputType(0);
  OutputType acc_b  = OutputType(0);
  OutputType acc_ab = OutputType(0);

  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    acc_a += a * a;
    acc_b += b * b;
    acc_ab += a * b;
  }

  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;

  // Use 1.0 - (cosine similarity) to calc the distance
  dist[outidx] = (OutputType)1.0 - acc_ab / (raft::sqrt(acc_a) * raft::sqrt(acc_b));
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveInnerProductKernel(OutputType* dist,
                                    const DataType* x,
                                    const DataType* y,
                                    std::int64_t m,
                                    std::int64_t n,
                                    std::int64_t k,
                                    bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) { return; }

  OutputType acc_ab = OutputType(0);

  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    acc_ab += a * b;
  }

  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc_ab;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveHellingerDistanceKernel(OutputType* dist,
                                         const DataType* x,
                                         const DataType* y,
                                         std::int64_t m,
                                         std::int64_t n,
                                         std::int64_t k,
                                         bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) { return; }

  OutputType acc_ab = OutputType(0);

  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    acc_ab += raft::sqrt(a) * raft::sqrt(b);
  }

  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;

  // Adjust to replace NaN in sqrt with 0 if input to sqrt is negative
  acc_ab         = 1 - acc_ab;
  auto rectifier = (!signbit(acc_ab));
  dist[outidx]   = raft::sqrt(rectifier * acc_ab);
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveLpUnexpDistanceKernel(OutputType* dist,
                                       const DataType* x,
                                       const DataType* y,
                                       std::int64_t m,
                                       std::int64_t n,
                                       std::int64_t k,
                                       bool isRowMajor,
                                       OutputType p)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    auto diff         = raft::abs(a - b);
    acc += raft::pow(diff, p);
  }
  auto one_over_p     = 1 / p;
  acc                 = raft::pow(acc, one_over_p);
  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveHammingDistanceKernel(OutputType* dist,
                                       const DataType* x,
                                       const DataType* y,
                                       std::int64_t m,
                                       std::int64_t n,
                                       std::int64_t k,
                                       bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    acc += (a != b);
  }
  acc                 = acc / k;
  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveJensenShannonDistanceKernel(OutputType* dist,
                                             const DataType* x,
                                             const DataType* y,
                                             std::int64_t m,
                                             std::int64_t n,
                                             std::int64_t k,
                                             bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);

    OutputType m = 0.5f * (a + b);
    bool a_zero  = a == 0;
    bool b_zero  = b == 0;

    OutputType p = (!a_zero * m) / (a_zero + a);
    OutputType q = (!b_zero * m) / (b_zero + b);

    bool p_zero = p == 0;
    bool q_zero = q == 0;

    acc += (-a * (!p_zero * log(p + p_zero))) + (-b * (!q_zero * log(q + q_zero)));
  }
  acc                 = raft::sqrt(0.5f * acc);
  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveRussellRaoDistanceKernel(OutputType* dist,
                                          const DataType* x,
                                          const DataType* y,
                                          std::int64_t m,
                                          std::int64_t n,
                                          std::int64_t k,
                                          bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    acc += (a * b);
  }
  acc                 = (k - acc) / k;
  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveKLDivergenceDistanceKernel(OutputType* dist,
                                            const DataType* x,
                                            const DataType* y,
                                            std::int64_t m,
                                            std::int64_t n,
                                            std::int64_t k,
                                            bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    bool b_zero       = (b == 0);
    bool a_zero       = (a == 0);
    acc += a * (log(a + a_zero) - log(b + b_zero));
  }
  acc                 = 0.5f * acc;
  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType = DataType>
RAFT_KERNEL naiveCorrelationDistanceKernel(OutputType* dist,
                                           const DataType* x,
                                           const DataType* y,
                                           std::int64_t m,
                                           std::int64_t n,
                                           std::int64_t k,
                                           bool isRowMajor)
{
  std::int64_t midx = threadIdx.x + blockIdx.x * blockDim.x;
  std::int64_t nidx = threadIdx.y + blockIdx.y * blockDim.y;
  if (midx >= m || nidx >= n) return;
  OutputType acc = OutputType(0);
  auto a_norm    = OutputType(0);
  auto b_norm    = OutputType(0);
  auto a_sq_norm = OutputType(0);
  auto b_sq_norm = OutputType(0);
  for (std::int64_t i = 0; i < k; ++i) {
    std::int64_t xidx = isRowMajor ? i + midx * k : i * m + midx;
    std::int64_t yidx = isRowMajor ? i + nidx * k : i * n + nidx;
    auto a            = half2float(x[xidx]);
    auto b            = half2float(y[yidx]);
    a_norm += a;
    b_norm += b;
    a_sq_norm += (a * a);
    b_sq_norm += (b * b);
    acc += (a * b);
  }

  auto numer   = k * acc - (a_norm * b_norm);
  auto Q_denom = k * a_sq_norm - (a_norm * a_norm);
  auto R_denom = k * b_sq_norm - (b_norm * b_norm);

  acc = 1 - (numer / raft::sqrt(Q_denom * R_denom));

  std::int64_t outidx = isRowMajor ? midx * n + nidx : midx + m * nidx;
  dist[outidx]        = acc;
}

template <typename DataType, typename OutputType>
void naiveDistance(OutputType* dist,
                   const DataType* x,
                   const DataType* y,
                   std::int64_t m,
                   std::int64_t n,
                   std::int64_t k,
                   cuvs::distance::DistanceType type,
                   bool isRowMajor,
                   OutputType metric_arg,
                   cudaStream_t stream)
{
  static const dim3 TPB(4, 256, 1);
  dim3 nblks(raft::ceildiv(m, (std::int64_t)TPB.x), raft::ceildiv(n, (std::int64_t)TPB.y), 1);

  switch (type) {
    case cuvs::distance::DistanceType::Canberra:
    case cuvs::distance::DistanceType::Linf:
    case cuvs::distance::DistanceType::L1:
      naiveL1_Linf_CanberraDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, type, isRowMajor);
      break;
    case cuvs::distance::DistanceType::L2SqrtUnexpanded:
    case cuvs::distance::DistanceType::L2Unexpanded:
    case cuvs::distance::DistanceType::L2SqrtExpanded:
    case cuvs::distance::DistanceType::L2Expanded:
      naiveDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, type, isRowMajor);
      break;
    case cuvs::distance::DistanceType::CosineExpanded:
      naiveCosineDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::HellingerExpanded:
      naiveHellingerDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::LpUnexpanded:
      naiveLpUnexpDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor, metric_arg);
      break;
    case cuvs::distance::DistanceType::HammingUnexpanded:
      naiveHammingDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::InnerProduct:
      naiveInnerProductKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::JensenShannon:
      naiveJensenShannonDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::RusselRaoExpanded:
      naiveRussellRaoDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::KLDivergence:
      naiveKLDivergenceDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    case cuvs::distance::DistanceType::CorrelationExpanded:
      naiveCorrelationDistanceKernel<DataType, OutputType>
        <<<nblks, TPB, 0, stream>>>(dist, x, y, m, n, k, isRowMajor);
      break;
    default: FAIL() << "should be here\n";
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename DataType>
void fillDistanceInputs(raft::resources const& handle,
                        unsigned long long int seed,
                        cuvs::distance::DistanceType distanceType,
                        DataType* x,
                        std::int64_t x_len,
                        DataType* y,
                        std::int64_t y_len)
{
  raft::random::RngState r(seed);
  if (distanceType == cuvs::distance::DistanceType::HellingerExpanded ||
      distanceType == cuvs::distance::DistanceType::JensenShannon ||
      distanceType == cuvs::distance::DistanceType::KLDivergence) {
    // Hellinger works only on positive numbers
    raft::random::uniform(handle, r, x, x_len, DataType(0.0), DataType(1.0));
    if (y != nullptr) { raft::random::uniform(handle, r, y, y_len, DataType(0.0), DataType(1.0)); }
  } else if (distanceType == cuvs::distance::DistanceType::RusselRaoExpanded) {
    raft::random::uniform(handle, r, x, x_len, DataType(0.0), DataType(1.0));
    if (y != nullptr) { raft::random::uniform(handle, r, y, y_len, DataType(0.0), DataType(1.0)); }
    // Russel rao works on boolean values.
    raft::random::bernoulli(handle, r, x, x_len, 0.5f);
    if (y != nullptr) { raft::random::bernoulli(handle, r, y, y_len, 0.5f); }
  } else {
    raft::random::uniform(handle, r, x, x_len, DataType(-1.0), DataType(1.0));
    if (y != nullptr) { raft::random::uniform(handle, r, y, y_len, DataType(-1.0), DataType(1.0)); }
  }
}

template void naiveDistance<float, float>(float*,
                                          const float*,
                                          const float*,
                                          std::int64_t,
                                          std::int64_t,
                                          std::int64_t,
                                          cuvs::distance::DistanceType,
                                          bool,
                                          float,
                                          cudaStream_t);
template void naiveDistance<double, double>(double*,
                                            const double*,
                                            const double*,
                                            std::int64_t,
                                            std::int64_t,
                                            std::int64_t,
                                            cuvs::distance::DistanceType,
                                            bool,
                                            double,
                                            cudaStream_t);
template void naiveDistance<half, float>(float*,
                                         const half*,
                                         const half*,
                                         std::int64_t,
                                         std::int64_t,
                                         std::int64_t,
                                         cuvs::distance::DistanceType,
                                         bool,
                                         float,
                                         cudaStream_t);

template void fillDistanceInputs<float>(raft::resources const&,
                                        unsigned long long int,
                                        cuvs::distance::DistanceType,
                                        float*,
                                        std::int64_t,
                                        float*,
                                        std::int64_t);
template void fillDistanceInputs<double>(raft::resources const&,
                                         unsigned long long int,
                                         cuvs::distance::DistanceType,
                                         double*,
                                         std::int64_t,
                                         double*,
                                         std::int64_t);
template void fillDistanceInputs<half>(raft::resources const&,
                                       unsigned long long int,
                                       cuvs::distance::DistanceType,
                                       half*,
                                       std::int64_t,
                                       half*,
                                       std::int64_t);

}  // end namespace distance
}  // namespace cuvs
