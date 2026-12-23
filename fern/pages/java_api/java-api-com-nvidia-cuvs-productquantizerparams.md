---
slug: api-reference/java-api-com-nvidia-cuvs-productquantizerparams
---

# ProductQuantizerParams

_Java package: `com.nvidia.cuvs`_

```java
public class ProductQuantizerParams
```

Parameters for product quantizer (PQ) training. Pass an instance to
`CagraIndex#makePqDataset(CagraIndex.PaddedDatasetHandle, ProductQuantizerParams)` to
control how a CAGRA-Q dataset is compressed. Instances are immutable; create one with a
`Builder`.

## Public and Protected Members

### getPqBits

```java
public int getPqBits()
```

Gets the bit length of the vector element after compression by PQ.

**Returns**

the bit length of the vector element after compression by PQ

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:38`_

### getPqDim

```java
public int getPqDim()
```

Gets the dimensionality of the vector after compression by PQ. When zero, an optimal value is
selected using a heuristic.

**Returns**

the dimensionality of the vector after compression by PQ

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:48`_

### getUseSubspaces

```java
public boolean getUseSubspaces()
```

Gets whether one PQ codebook is used for each subspace. When false, a single PQ codebook is
used.

**Returns**

true if PQ uses one codebook per subspace

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:58`_

### getUseVq

```java
public boolean getUseVq()
```

Gets whether vector quantization (VQ, using k-means) is applied before PQ. When false, only
product quantization is used.

**Returns**

true if VQ is used before PQ

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:68`_

### getVqNCenters

```java
public int getVqNCenters()
```

Gets the vector quantization (VQ) codebook size, the number of "coarse cluster centers". When
zero, an optimal value is selected using a heuristic. When one, only product quantization is
used.

**Returns**

the VQ codebook size

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:79`_

### getKmeansNIters

```java
public int getKmeansNIters()
```

Gets the number of iterations searching for k-means centers, in both the VQ and PQ phases.

**Returns**

the number of k-means iterations

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:88`_

### getMaxTrainPointsPerPqCode

```java
public int getMaxTrainPointsPerPqCode()
```

Gets the maximum number of data points used per PQ code when training the PQ codebook. More
points can improve codebook quality but increase build time.

**Returns**

the maximum number of training points per PQ code

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:98`_

### getMaxTrainPointsPerVqCluster

```java
public int getMaxTrainPointsPerVqCluster()
```

Gets the maximum number of data points used per VQ cluster when training the VQ codebook.

**Returns**

the maximum number of training points per VQ cluster

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:107`_

### Builder

```java
public Builder()
```

Creates a builder with the default parameter values.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:123`_

### withPqBits

```java
public Builder withPqBits(int value)
```

Sets the bit length of the vector element after compression by PQ. Possible values are in
[4, 16]. Fewer bits give a smaller index and faster search but lower recall. Defaults to 8.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | the bit length of the vector element after compression by PQ |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:132`_

### withPqDim

```java
public Builder withPqDim(int value)
```

Sets the dimensionality of the vector after compression by PQ. When zero, an optimal value is
selected using a heuristic. The dataset dimension must be a multiple of this value. Defaults
to 0.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | the dimensionality of the vector after compression by PQ |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:145`_

### withUseSubspaces

```java
public Builder withUseSubspaces(boolean value)
```

Sets whether to use one PQ codebook for each subspace. When false, a single PQ codebook is
used. Defaults to true.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | whether to use one PQ codebook per subspace |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:157`_

### withUseVq

```java
public Builder withUseVq(boolean value)
```

Sets whether to apply vector quantization (VQ, using k-means) before PQ. When false, only
product quantization is used. Defaults to false.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | whether to use VQ before PQ |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:169`_

### withVqNCenters

```java
public Builder withVqNCenters(int value)
```

Sets the vector quantization (VQ) codebook size, the number of "coarse cluster centers". When
zero, an optimal value is selected using a heuristic. When one, only product quantization is
used. Defaults to 0.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | the VQ codebook size |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:182`_

### withKmeansNIters

```java
public Builder withKmeansNIters(int value)
```

Sets the number of iterations searching for k-means centers, in both the VQ and PQ phases.
Defaults to 25.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | the number of k-means iterations |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:194`_

### withMaxTrainPointsPerPqCode

```java
public Builder withMaxTrainPointsPerPqCode(int value)
```

Sets the maximum number of data points used per PQ code when training the PQ codebook. More
points can improve codebook quality but increase build time. Defaults to 256.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | the maximum number of training points per PQ code |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:206`_

### withMaxTrainPointsPerVqCluster

```java
public Builder withMaxTrainPointsPerVqCluster(int value)
```

Sets the maximum number of data points used per VQ cluster when training the VQ codebook.
Defaults to 1024.

**Parameters**

| Name | Description |
| --- | --- |
| `value` | the maximum number of training points per VQ cluster |

**Returns**

this builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:218`_

### build

```java
public ProductQuantizerParams build()
```

Builds a `ProductQuantizerParams` with the values set on this builder.

**Returns**

a new `ProductQuantizerParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:228`_

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/ProductQuantizerParams.java:13`_
