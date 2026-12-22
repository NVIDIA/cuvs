---
slug: api-reference/java-api-com-nvidia-cuvs-cuvsivfpqsearchparams
---

# CuVSIvfPqSearchParams

_Java package: `com.nvidia.cuvs`_

```java
public class CuVSIvfPqSearchParams
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:9`_

## Public and Protected Members

### getnProbes

```java
public int getnProbes()
```

Gets the number of clusters to search

**Returns**

the number of clusters to search

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:72`_

### getLutDtype

```java
public CudaDataType getLutDtype()
```

Gets the data type of look up table to be created dynamically at search time

**Returns**

the data type of look up table to be created dynamically at search time

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:82`_

### getInternalDistanceDtype

```java
public CudaDataType getInternalDistanceDtype()
```

Gets the storage data type for distance/similarity computed at search time

**Returns**

the storage data type for distance/similarity computed at search time

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:91`_

### getPreferredShmemCarveout

```java
public double getPreferredShmemCarveout()
```

Gets the preferred fraction of SM's unified memory / L1 cache to be used as
shared memory

**Returns**

the preferred fraction of SM's unified memory / L1 cache to be used as shared memory

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:102`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:107`_

## CuVSIvfPqSearchParams.Builder

```java
public static class Builder
```

Builder configures and creates an instance of `CuVSIvfPqSearchParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:122`_

### Builder

```java
public Builder()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:168`_

### withNProbes

```java
public Builder withNProbes(int nProbes)
```

Sets the number of clusters to search.

**Parameters**

| Name | Description |
| --- | --- |
| `nProbes` | the number of clusters to search |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:176`_

### withLutDtype

```java
public Builder withLutDtype(CudaDataType lutDtype)
```

Sets the the data type of look up table to be created dynamically at search
time.

**Parameters**

| Name | Description |
| --- | --- |
| `lutDtype` | the data type of look up table to be created dynamically at search time |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:189`_

### withInternalDistanceDtype

```java
public Builder withInternalDistanceDtype(CudaDataType internalDistanceDtype)
```

Sets the storage data type for distance/similarity computed at search time.

**Parameters**

| Name | Description |
| --- | --- |
| `internalDistanceDtype` | storage data type for distance/similarity computed at search time |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:201`_

### withPreferredShmemCarveout

```java
public Builder withPreferredShmemCarveout(double preferredShmemCarveout)
```

Sets the preferred fraction of SM's unified memory / L1 cache to be used as
shared memory.

**Parameters**

| Name | Description |
| --- | --- |
| `preferredShmemCarveout` | preferred fraction of SM's unified memory / L1 cache to be used as shared memory |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:214`_

### build

```java
public CuVSIvfPqSearchParams build()
```

Builds an instance of `CuVSIvfPqSearchParams`.

**Returns**

an instance of `CuVSIvfPqSearchParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSIvfPqSearchParams.java:224`_
