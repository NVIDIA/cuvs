---
slug: api-reference/java-api-com-nvidia-cuvs-cuvsivfpqparams
---

# CuVSIvfPqParams

_Java package: `com.nvidia.cuvs`_

```java
public class CuVSIvfPqParams
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:7`_

## Public and Protected Members

### getIndexParams

```java
public CuVSIvfPqIndexParams getIndexParams()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:30`_

### getSearchParams

```java
public CuVSIvfPqSearchParams getSearchParams()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:38`_

### getRefinementRate

```java
public float getRefinementRate()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:46`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:51`_

## CuVSIvfPqParams.Builder

```java
public static class Builder
```

Builder configures and creates an instance of `CuVSIvfPqParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:64`_

### Builder

```java
public Builder()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:76`_

### withCuVSIvfPqIndexParams

```java
public Builder withCuVSIvfPqIndexParams(CuVSIvfPqIndexParams cuVSIvfPqIndexParams)
```

Sets the CuVS IVF_PQ index parameters.

**Parameters**

| Name | Description |
| --- | --- |
| `cuVSIvfPqIndexParams` | the CuVS IVF_PQ index parameters |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:84`_

### withCuVSIvfPqSearchParams

```java
public Builder withCuVSIvfPqSearchParams(CuVSIvfPqSearchParams cuVSIvfPqSearchParams)
```

Sets the CuVS IVF_PQ search parameters.

**Parameters**

| Name | Description |
| --- | --- |
| `cuVSIvfPqSearchParams` | the CuVS IVF_PQ search parameters |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:95`_

### withRefinementRate

```java
public Builder withRefinementRate(float refinementRate)
```

Sets the refinement rate, default 2.0.

**Parameters**

| Name | Description |
| --- | --- |
| `refinementRate` | the refinement rate |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:106`_

### build

```java
public CuVSIvfPqParams build()
```

Builds an instance of `CuVSIvfPqParams`.

**Returns**

an instance of `CuVSIvfPqParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqParams.java:116`_
