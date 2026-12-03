---
slug: api-reference/java-api-com-nvidia-cuvs-hnswindex
---

# HnswIndex

_Java package: `com.nvidia.cuvs`_

```java
public interface HnswIndex extends AutoCloseable
```

`HnswIndex` encapsulates a HNSW index, along with methods to interact
with it.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:17`_

## Public and Protected Members

### close

```java
@Override void close() throws Exception
```

Invokes the native destroy_hnsw_index to de-allocate the HNSW index

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:23`_

### search

```java
SearchResults search(HnswQuery query) throws Throwable
```

Invokes the native search_hnsw_index via the Panama API for searching a HNSW
index.

**Parameters**

| Name | Description |
| --- | --- |
| `query` | an instance of `HnswQuery` holding the query vectors and other parameters |

**Returns**

an instance of `SearchResults` containing the results

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:33`_

### newBuilder

```java
static HnswIndex.Builder newBuilder(CuVSResources cuvsResources)
```

Creates a new Builder with an instance of `CuVSResources`.

**Parameters**

| Name | Description |
| --- | --- |
| `cuvsResources` | an instance of `CuVSResources` |

**Throws**

| Type | Description |
| --- | --- |
| `UnsupportedOperationException` | if the provider does not cuvs |

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:41`_

### fromCagra

```java
static HnswIndex fromCagra(HnswIndexParams hnswParams, CagraIndex cagraIndex) throws Throwable
```

Creates an HNSW index from an existing CAGRA index.

**Parameters**

| Name | Description |
| --- | --- |
| `hnswParams` | Parameters for the HNSW index |
| `cagraIndex` | The CAGRA index to convert from |

**Returns**

A new HNSW index

**Throws**

| Type | Description |
| --- | --- |
| `Throwable` | if an error occurs during conversion |

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:54`_

### build

```java
static HnswIndex build(CuVSResources resources, HnswIndexParams hnswParams, CuVSMatrix dataset) throws Throwable
```

Builds an HNSW index from HNSW parameters. The graph is built on the GPU and converted to an
HNSW index that can be searched on the CPU. The graph build algorithm is selected automatically
unless explicit ACE parameters are provided.

**Parameters**

| Name | Description |
| --- | --- |
| `resources` | The CuVS resources |
| `hnswParams` | Parameters for the HNSW index |
| `dataset` | The dataset to build the index from |

**Returns**

A new HNSW index ready for search

**Throws**

| Type | Description |
| --- | --- |
| `Throwable` | if an error occurs during building |

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:71`_

## HnswIndex.Builder

```java
public static interface Builder
```

Builder helps configure and create an instance of `HnswIndex`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:82`_

### from

```java
Builder from(InputStream inputStream)
```

Sets an instance of InputStream typically used when index deserialization is
needed.

**Parameters**

| Name | Description |
| --- | --- |
| `inputStream` | an instance of `InputStream` |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:91`_

### withIndexParams

```java
Builder withIndexParams(HnswIndexParams hnswIndexParameters)
```

Registers an instance of configured `HnswIndexParams` with this
Builder.

**Parameters**

| Name | Description |
| --- | --- |
| `hnswIndexParameters` | An instance of HnswIndexParams. |

**Returns**

An instance of this Builder.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:100`_

### build

```java
HnswIndex build() throws Throwable
```

Builds and returns an instance of CagraIndex.

**Returns**

an instance of CagraIndex

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/HnswIndex.java:107`_
