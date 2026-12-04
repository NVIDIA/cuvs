---
slug: api-reference/lucene-api-com-nvidia-cuvs-lucene-cuvs2510gpuvectorswriter
---

# CuVS2510GPUVectorsWriter

_Java package: `com.nvidia.cuvs.lucene`_

```java
public class CuVS2510GPUVectorsWriter extends KnnVectorsWriter
```

extends upon KnnVectorsWriter and has implementation for critical methods like flush, merge etc.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:60`_

## Public and Protected Members

### CuVS2510GPUVectorsWriter

```java
public CuVS2510GPUVectorsWriter(SegmentWriteState state, GPUSearchParams gpuSearchParams, FlatVectorsWriter flatVectorsWriter) throws IOException
```

Initializes `CuVS2510GPUVectorsWriter`.

**Parameters**

| Name | Description |
| --- | --- |
| `state` | instance of the SegmentWriteState |
| `gpuSearchParams` | An instance of `GPUSearchParams` |
| `flatVectorsWriter` | instance of FlatVectorsWriter |

**Throws**

| Type | Description |
| --- | --- |
| `IOException` | I/O exceptions |

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:114`_

### addField

```java
@Override public KnnFieldVectorsWriter<?> addField(FieldInfo fieldInfo) throws IOException
```

Add new field for indexing.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:154`_

### flush

```java
@Override public void flush(int maxDoc, DocMap sortMap) throws IOException
```

Creates the CAGRA and/or brute force indexes and writes them to the disk.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:297`_

### ramBytesUsed

```java
@Override public long ramBytesUsed()
```

Returns the memory usage of this object in bytes.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:682`_

### finish

```java
@Override public void finish() throws IOException
```

Called once at the end before close.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:694`_

### close

```java
@Override public void close() throws IOException
```

Close the applicable resources.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:714`_

### mergeOneField

```java
// Since Lucene 10.5
@Override public IORunnable mergeOneField(FieldInfo fieldInfo, MergeState mergeState) throws IOException
// Lucene 10.2 to 10.4
@Override public void mergeOneField(FieldInfo fieldInfo, MergeState mergeState) throws IOException
```

Merges one field, building its index as it does, and returns `null`: nothing is left
for Lucene to run once every field has been merged. On Lucene 10.2 to 10.4, it returns nothing
(`void`).

_Source: `java/cuvs-lucene/compat/knn-vectors-writer-105-iorunnable/src/main/java/com/nvidia/cuvs/lucene/CompatKnnVectorsWriter.java:31`_

## CuVS2510GPUVectorsWriter.IndexType

```java
public enum IndexType
```

The cuVS index Types.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:79`_

**Constants**

| Name | Description |
| --- | --- |
| `CAGRA(true, false)` | Builds a CAGRA index. |
| `BRUTE_FORCE(false, true)` | Builds a Brute Force index. |
| `CAGRA_AND_BRUTE_FORCE(true, true)` | Builds both - CAGRA and Brute Force indexes. |

### isCagra

```java
public boolean isCagra()
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:96`_

### isBruteForce

```java
public boolean isBruteForce()
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/CuVS2510GPUVectorsWriter.java:100`_
