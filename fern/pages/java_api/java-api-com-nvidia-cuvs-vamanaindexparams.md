---
slug: api-reference/java-api-com-nvidia-cuvs-vamanaindexparams
---

# VamanaIndexParams

_Java package: `com.nvidia.cuvs`_

```java
public class VamanaIndexParams
```

Supplemental parameters to build a Vamana index.

The defaults match the native `cuvs::neighbors::vamana::index_params`
defaults.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:18`_

## Public and Protected Members

### supportedGraphDegrees

```java
public static int[] supportedGraphDegrees()
```

Returns the graph degrees the native Vamana builder supports.

**Returns**

a copy of the supported graph degrees, in ascending order

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:31`_

### getGraphDegree

```java
public int getGraphDegree()
```

Gets the maximum degree of the output graph, the R parameter in the Vamana
literature.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:98`_

### getVisitedSize

```java
public int getVisitedSize()
```

Gets the maximum number of visited nodes per search, the L parameter in the
Vamana literature.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:106`_

### getVamanaIters

```java
public float getVamanaIters()
```

Gets the number of Vamana vector insertion iterations.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:113`_

### getAlpha

```java
public float getAlpha()
```

Gets the alpha pruning parameter.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:120`_

### getMaxFraction

```java
public float getMaxFraction()
```

Gets the maximum fraction of the dataset inserted per batch.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:127`_

### getBatchBase

```java
public float getBatchBase()
```

Gets the growth rate base for batch sizes.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:134`_

### getQueueSize

```java
public int getQueueSize()
```

Gets the candidate queue size.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:141`_

### getReverseBatchSize

```java
public int getReverseBatchSize()
```

Gets the maximum batch size of reverse edge processing.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:148`_

### getMetric

```java
public CuvsDistanceType getMetric()
```

Gets the distance metric.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:155`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:160`_

## VamanaIndexParams.CuvsDistanceType

```java
public enum CuvsDistanceType
```

Distance metric types supported by the Vamana builder.

The native build kernel accepts these two only. Other metrics fail inside
the kernel rather than at parameter validation time, so they are not
exposed here.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:42`_

**Constants**

| Name | Description |
| --- | --- |
| `L2Expanded(0)` | Squared L2. |
| `L2SqrtExpanded(1)` | Euclidean, the square root of `L2Expanded`. |

### value

```java
public final int value
```

The value for the enum choice.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:56`_

## VamanaIndexParams.Builder

```java
public static class Builder
```

Builder configures and creates an instance of `VamanaIndexParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:185`_

### Builder

```java
public Builder()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:197`_

### withGraphDegree

```java
public Builder withGraphDegree(int graphDegree)
```

Sets the maximum degree of the output graph.

**Parameters**

| Name | Description |
| --- | --- |
| `graphDegree` | the graph degree, one of `VamanaIndexParams.supportedGraphDegrees()` |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:206`_

### withVisitedSize

```java
public Builder withVisitedSize(int visitedSize)
```

Sets the maximum number of visited nodes per search.

The native builder requires this to be greater than the graph degree.

**Parameters**

| Name | Description |
| --- | --- |
| `visitedSize` | the visited size |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:219`_

### withVamanaIters

```java
public Builder withVamanaIters(float vamanaIters)
```

Sets the number of Vamana vector insertion iterations.

**Parameters**

| Name | Description |
| --- | --- |
| `vamanaIters` | the iteration count |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:230`_

### withAlpha

```java
public Builder withAlpha(float alpha)
```

Sets the alpha pruning parameter.

**Parameters**

| Name | Description |
| --- | --- |
| `alpha` | the alpha value |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:241`_

### withMaxFraction

```java
public Builder withMaxFraction(float maxFraction)
```

Sets the maximum fraction of the dataset inserted per batch. A larger
batch decreases graph quality but improves build speed.

**Parameters**

| Name | Description |
| --- | --- |
| `maxFraction` | the maximum fraction |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:253`_

### withBatchBase

```java
public Builder withBatchBase(float batchBase)
```

Sets the growth rate base for batch sizes.

**Parameters**

| Name | Description |
| --- | --- |
| `batchBase` | the batch base |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:264`_

### withQueueSize

```java
public Builder withQueueSize(int queueSize)
```

Sets the candidate queue size. The native builder expects a value of the
form `(2^x) - 1`.

**Parameters**

| Name | Description |
| --- | --- |
| `queueSize` | the queue size |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:276`_

### withReverseBatchSize

```java
public Builder withReverseBatchSize(int reverseBatchSize)
```

Sets the maximum batch size of reverse edge processing, which bounds the
memory footprint of that stage.

**Parameters**

| Name | Description |
| --- | --- |
| `reverseBatchSize` | the reverse batch size |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:288`_

### withMetric

```java
public Builder withMetric(CuvsDistanceType metric)
```

Sets the distance metric.

**Parameters**

| Name | Description |
| --- | --- |
| `metric` | the distance metric |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:299`_

### build

```java
public VamanaIndexParams build()
```

Builds an instance of `VamanaIndexParams`.

**Returns**

an instance of `VamanaIndexParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/VamanaIndexParams.java:309`_
