---
slug: api-reference/cpp-api-distance-grammian
---

# Grammian

_Source header: `cuvs/distance/grammian.hpp`_

## Types

<a id="distance-kernels-grammatrixbase"></a>
### distance::kernels::GramMatrixBase

Base class for Gram matrices.

Each entry `out(i, j)` is the kernel evaluated on row `i` of `x1` and row `j` of `x2`. The base class uses the dot product. The output view determines the memory layout.

```cpp
template <typename math_t>
class GramMatrixBase;
```

<a id="distance-kernels-polynomialkernel"></a>
### distance::kernels::PolynomialKernel

Create a kernel matrix using polynomial kernel function.

```cpp
template <typename math_t, typename exp_t>
class PolynomialKernel;
```

<a id="distance-kernels-tanhkernel"></a>
### distance::kernels::TanhKernel

Create a kernel matrix using tanh kernel function.

```cpp
template <typename math_t>
class TanhKernel;
```

<a id="distance-kernels-rbfkernel"></a>
### distance::kernels::RBFKernel

Create a kernel matrix using RBF kernel function.

```cpp
template <typename math_t>
class RBFKernel;
```
