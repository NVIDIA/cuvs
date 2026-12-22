---
slug: api-reference/java-api-com-nvidia-cuvs-hnswindexparams
---

# HnswIndexParams

_Java package: `com.nvidia.cuvs`_

```java
public class HnswIndexParams
```

Supplemental parameters to build HNSW index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:12`_

## Public and Protected Members

### getHierarchy

```java
public CuvsHnswHierarchy getHierarchy()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:99`_

### getEfConstruction

```java
public int getEfConstruction()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:107`_

### getNumThreads

```java
public int getNumThreads()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:115`_

### getVectorDimension

```java
public int getVectorDimension()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:123`_

### getM

```java
public long getM()
```

Gets the HNSW M parameter: number of bi-directional links per node
used to derive the internal graph build parameters for GPU construction.

**Returns**

the M parameter

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:133`_

### getMetric

```java
public CuvsDistanceType getMetric()
```

Gets the distance metric type.

**Returns**

the metric type

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:142`_

### getAceParams

```java
public HnswAceParams getAceParams()
```

Gets the optional ACE parameters for explicit out-of-core graph construction. When not set, the
graph build algorithm is selected automatically.

**Returns**

the ACE parameters, or null if not set

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:152`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:157`_

## HnswIndexParams.CuvsDistanceType

```java
public enum CuvsDistanceType
```

Distance metric types

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:17`_

**Constants**

| Name | Description |
| --- | --- |
| `L2Expanded(0)` |  |
| `InnerProduct(2)` |  |

### value

```java
public final int value
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:21`_

## HnswIndexParams.CuvsHnswHierarchy

```java
public enum CuvsHnswHierarchy
```

Hierarchy for HNSW index when converting from CAGRA index

NOTE: When the value is `NONE`, the HNSW index is built as a base-layer-only
index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:34`_

**Constants**

| Name | Description |
| --- | --- |
| `NONE(0)` | Flat hierarchy, search is base-layer only |
| `CPU(1)` | Full hierarchy is built using the CPU |
| `GPU(2)` | Full hierarchy is built using the GPU |

### value

```java
public final int value
```

The value for the enum choice.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:54`_

## HnswIndexParams.HnswHierarchy

```java
public static class HnswHierarchy
```

Alias for `CuvsHnswHierarchy` for convenience.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:64`_

### NONE

```java
public static final CuvsHnswHierarchy NONE
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:65`_

### CPU

```java
public static final CuvsHnswHierarchy CPU
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:66`_

### GPU

```java
public static final CuvsHnswHierarchy GPU
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:67`_

## HnswIndexParams.Builder

```java
public static class Builder
```

Builder configures and creates an instance of `HnswIndexParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:178`_

### Builder

```java
public Builder()
```

Constructs this Builder with an instance of Arena.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:191`_

### withHierarchy

```java
public Builder withHierarchy(CuvsHnswHierarchy hierarchy)
```

Sets the hierarchy for HNSW index when converting from CAGRA index.

NOTE: When the value is `NONE`, the HNSW index is built as a base-layer-only
index.

**Parameters**

| Name | Description |
| --- | --- |
| `hierarchy` | the hierarchy for HNSW index when converting from CAGRA index |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:203`_

### withEfConstruction

```java
public Builder withEfConstruction(int efConstruction)
```

Sets the maximum candidate list size used during index construction.

**Parameters**

| Name | Description |
| --- | --- |
| `efConstruction` | the maximum candidate list size used during construction |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:214`_

### withNumThreads

```java
public Builder withNumThreads(int numThreads)
```

Sets the number of host threads to use to construct hierarchy when hierarchy
is `CPU`.

**Parameters**

| Name | Description |
| --- | --- |
| `numThreads` | the number of threads |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:226`_

### withVectorDimension

```java
public Builder withVectorDimension(int vectorDimension)
```

Sets the vector dimension

**Parameters**

| Name | Description |
| --- | --- |
| `vectorDimension` | the vector dimension |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:237`_

### withM

```java
public Builder withM(long m)
```

Sets the HNSW M parameter: number of bi-directional links per node used to derive the internal
graph build parameters for GPU construction.

**Parameters**

| Name | Description |
| --- | --- |
| `m` | the M parameter |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:249`_

### withMetric

```java
public Builder withMetric(CuvsDistanceType metric)
```

Sets the distance metric type.

**Parameters**

| Name | Description |
| --- | --- |
| `metric` | the metric type |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:260`_

### withAceParams

```java
public Builder withAceParams(HnswAceParams aceParams)
```

Sets optional ACE parameters for explicit out-of-core graph construction. When not set, the
graph build algorithm is selected automatically.

**Parameters**

| Name | Description |
| --- | --- |
| `aceParams` | the ACE parameters |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:272`_

### build

```java
public HnswIndexParams build()
```

Builds an instance of `HnswIndexParams`.

**Returns**

an instance of `HnswIndexParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndexParams.java:282`_
