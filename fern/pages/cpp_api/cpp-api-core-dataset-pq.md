---
slug: api-reference/cpp-api-core-dataset-pq
---

# PQ

_Source header: `cuvs/core/dataset/pq.hpp`_

## Types

<a id="pq-spec"></a>
### pq_spec

VQ+PQ compound dataset specification, mirroring the PQ dataset of cuvs/neighbors/common.hpp:

the two codebooks form the manifest, while the data slot keeps the encoded rows - the VQ label in the row prefix, followed by the packed PQ codes.

`BookPolicy` is the container policy of the codebooks (elements of `MathT`) and `CodePolicy` the one of the encoded rows (elements of `uint8_t`); a bound policy cannot be rebound to another element type, hence the two parameters.

```cpp
template <typename MathT, typename BookPolicy, typename CodePolicy>
struct pq_spec;
```
