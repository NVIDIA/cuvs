/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/distance/grammian.hpp>

namespace cuvs::distance::kernels {

template <typename math_t>
GramMatrixBase<math_t>* KernelFactory<math_t>::create(KernelParams params)
{
  GramMatrixBase<math_t>* res;
  // KernelParams is not templated, we convert the parameters to math_t here:
  math_t coef0 = params.coef0;
  math_t gamma = params.gamma;
  switch (params.kernel) {
    case LINEAR: res = new GramMatrixBase<math_t>(); break;
    case POLYNOMIAL: res = new PolynomialKernel<math_t, int>(params.degree, gamma, coef0); break;
    case TANH: res = new TanhKernel<math_t>(gamma, coef0); break;
    case RBF: res = new RBFKernel<math_t>(gamma); break;
    default: throw raft::exception("Kernel not implemented");
  }
  return res;
}

template class KernelFactory<float>;
template class KernelFactory<double>;

};  // end namespace cuvs::distance::kernels
