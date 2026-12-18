---
slug: api-reference/java-api-com-nvidia-cuvs-cuvshostmatrix
---

# CuVSHostMatrix

_Java package: `com.nvidia.cuvs`_

```java
public interface CuVSHostMatrix extends CuVSMatrix
```

A Dataset implementation backed by host (CPU) memory.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSHostMatrix.java:10`_

## Public and Protected Members

### get

```java
int get(int row, int col)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSHostMatrix.java:11`_

### toDevice

```java
default CuVSDeviceMatrix toDevice(CuVSResources resources)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CuVSHostMatrix.java:13`_
