---
slug: api-reference/java-api-com-nvidia-cuvs-gpuinfoprovider
---

# GPUInfoProvider

_Java package: `com.nvidia.cuvs`_

```java
public interface GPUInfoProvider
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:9`_

## Public and Protected Members

### MIN_COMPUTE_CAPABILITY_MAJOR

```java
static final int MIN_COMPUTE_CAPABILITY_MAJOR = 7
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:11`_

### MIN_COMPUTE_CAPABILITY_MINOR

```java
static final int MIN_COMPUTE_CAPABILITY_MINOR = 0
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:12`_

### MIN_DEVICE_MEMORY_IN_MB

```java
static final int MIN_DEVICE_MEMORY_IN_MB = 8192
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:14`_

### availableGPUs

```java
List<GPUInfo> availableGPUs()
```

Gets all the available GPUs

**Returns**

a list of `GPUInfo` objects with GPU details

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:21`_

### compatibleGPUs

```java
List<GPUInfo> compatibleGPUs()
```

Get the list of compatible GPUs based on compute capability &gt;= 7.0 and total
memory &gt;= 8GB

**Returns**

a list of compatible GPUs. See `GPUInfo`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:29`_

### getCurrentInfo

```java
CuVSResourcesInfo getCurrentInfo(CuVSResources resources)
```

Gets memory information relative to a `CuVSResources`

**Parameters**

| Name | Description |
| --- | --- |
| `resources` | from which to obtain memory information |

**Returns**

a `CuVSResourcesInfo` record containing the memory information

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/GPUInfoProvider.java:36`_
