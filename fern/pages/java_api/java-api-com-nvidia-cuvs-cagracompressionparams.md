---
slug: api-reference/java-api-com-nvidia-cuvs-cagracompressionparams
---

# CagraCompressionParams

_Java package: `com.nvidia.cuvs`_

```java
public class CagraCompressionParams
```

Supplemental compression parameters to build CAGRA Index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:12`_

## Public and Protected Members

### getPqBits

```java
public int getPqBits()
```

Gets the bit length of the vector element after compression by PQ.

**Returns**

the bit length of the vector element after compression by PQ.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:58`_

### getPqDim

```java
public int getPqDim()
```

Gets the dimensionality of the vector after compression by PQ.

**Returns**

the dimensionality of the vector after compression by PQ.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:67`_

### getVqNCenters

```java
public int getVqNCenters()
```

Gets the vector quantization (VQ) codebook size - number of “coarse cluster
centers”.

**Returns**

the vector quantization (VQ) codebook size - number of “coarse cluster centers”.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:78`_

### getKmeansNIters

```java
public int getKmeansNIters()
```

Gets the number of iterations searching for kmeans centers (both VQ and PQ
phases).

**Returns**

the number of iterations searching for kmeans centers (both VQ and PQ phases).

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:89`_

### getVqKmeansTrainsetFraction

```java
public double getVqKmeansTrainsetFraction()
```

Gets the fraction of data to use during iterative kmeans building (VQ phase).

**Returns**

the fraction of data to use during iterative kmeans building (VQ phase).

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:99`_

### getPqKmeansTrainsetFraction

```java
public double getPqKmeansTrainsetFraction()
```

Gets the fraction of data to use during iterative kmeans building (PQ phase).

**Returns**

the fraction of data to use during iterative kmeans building (PQ phase).

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:109`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:114`_

## CagraCompressionParams.Builder

```java
public static class Builder
```

Builder configures and creates an instance of `CagraCompressionParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:133`_

### Builder

```java
public Builder()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:142`_

### withPqBits

```java
public Builder withPqBits(int pqBits)
```

Sets the bit length of the vector element after compression by PQ.

Possible values: [4, 5, 6, 7, 8]. Hint: the smaller the ‘pq_bits’, the
smaller the index size and the better the search performance, but the lower
the recall.

**Parameters**

| Name | Description |
| --- | --- |
| `pqBits` |  |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:154`_

### withPqDim

```java
public Builder withPqDim(int pqDim)
```

Sets the dimensionality of the vector after compression by PQ.

When zero, an optimal value is selected using a heuristic.

**Parameters**

| Name | Description |
| --- | --- |
| `pqDim` |  |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:167`_

### withVqNCenters

```java
public Builder withVqNCenters(int vqNCenters)
```

Sets the vector quantization (VQ) codebook size - number of “coarse cluster
centers”.

When zero, an optimal value is selected using a heuristic.

**Parameters**

| Name | Description |
| --- | --- |
| `vqNCenters` |  |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:181`_

### withKmeansNIters

```java
public Builder withKmeansNIters(int kmeansNIters)
```

Sets the number of iterations searching for kmeans centers (both VQ and PQ
phases).

**Parameters**

| Name | Description |
| --- | --- |
| `kmeansNIters` |  |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:193`_

### withVqKmeansTrainsetFraction

```java
public Builder withVqKmeansTrainsetFraction(double vqKmeansTrainsetFraction)
```

Sets the fraction of data to use during iterative kmeans building (VQ phase).

When zero, an optimal value is selected using a heuristic.

**Parameters**

| Name | Description |
| --- | --- |
| `vqKmeansTrainsetFraction` |  |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:206`_

### withPqKmeansTrainsetFraction

```java
public Builder withPqKmeansTrainsetFraction(double pqKmeansTrainsetFraction)
```

Sets the fraction of data to use during iterative kmeans building (PQ phase).

When zero, an optimal value is selected using a heuristic.

**Parameters**

| Name | Description |
| --- | --- |
| `pqKmeansTrainsetFraction` |  |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:219`_

### build

```java
public CagraCompressionParams build()
```

Builds an instance of `CagraCompressionParams`.

**Returns**

an instance of `CagraCompressionParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraCompressionParams.java:229`_
