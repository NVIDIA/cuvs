---
slug: api-reference/java-api-com-nvidia-cuvs-synchronizedcuvsresources
---

# SynchronizedCuVSResources

_Java package: `com.nvidia.cuvs`_

```java
public class SynchronizedCuVSResources implements CuVSResources
```

A decorator for CuVSResources that guarantees synchronized (blocking) access to the wrapped CuVSResource

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/SynchronizedCuVSResources.java:13`_

## Public and Protected Members

### access

```java
@Override public ScopedAccess access()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/SynchronizedCuVSResources.java:28`_

### deviceId

```java
@Override public int deviceId()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/SynchronizedCuVSResources.java:34`_

### close

```java
@Override public void close()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/SynchronizedCuVSResources.java:39`_

### setWorkspacePool

```java
@Override public void setWorkspacePool(long sizeBytes)
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/SynchronizedCuVSResources.java:44`_

### tempDirectory

```java
@Override public Path tempDirectory()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/SynchronizedCuVSResources.java:54`_
