---
slug: api-reference/java-api-com-nvidia-cuvs-bruteforceindexparams
---

# BruteForceIndexParams

_Java package: `com.nvidia.cuvs`_

```java
public class BruteForceIndexParams
```

Supplemental parameters to build BRUTEFORCE index.

## Public and Protected Members

### getNumWriterThreads

```java
public int getNumWriterThreads()
```

Gets the number of threads used to build the index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BruteForceIndexParams.java:39`_

### getMetric

```java
public CuvsDistanceType getMetric()
```

Gets the distance metric the index is built with.

**Returns**

the distance metric

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BruteForceIndexParams.java:49`_

### withNumWriterThreads

```java
public Builder withNumWriterThreads(int numWriterThreads)
```

Sets the number of writer threads to use for indexing.

**Parameters**

| Name | Description |
| --- | --- |
| `numWriterThreads` | number of writer threads to use |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BruteForceIndexParams.java:78`_

### withMetric

```java
public Builder withMetric(CuvsDistanceType metric)
```

Sets the distance metric to build the index with. The default is `CuvsDistanceType#L2Expanded`.

The supported metrics are `CuvsDistanceType#L2Expanded`, `CuvsDistanceType#InnerProduct` and `CuvsDistanceType#CosineExpanded`.

The index keeps its metric when it is serialized, and searches return distances in that
metric: smaller is closer for `CuvsDistanceType#L2Expanded` and `CuvsDistanceType#CosineExpanded`, larger is closer for `CuvsDistanceType#InnerProduct`.

Cosine distance is undefined for a zero vector, so `CuvsDistanceType#CosineExpanded` does not support zero vectors in the dataset or the
queries; results involving them are unspecified.

**Parameters**

| Name | Description |
| --- | --- |
| `metric` | the distance metric |

**Returns**

an instance of Builder

**Throws**

| Type | Description |
| --- | --- |
| `IllegalArgumentException` | if `metric` is not one of the supported metrics |

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BruteForceIndexParams.java:104`_

### build

```java
public BruteForceIndexParams build()
```

Builds an instance of `BruteForceIndexParams`.

**Returns**

an instance of `BruteForceIndexParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BruteForceIndexParams.java:119`_

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/BruteForceIndexParams.java:18`_
