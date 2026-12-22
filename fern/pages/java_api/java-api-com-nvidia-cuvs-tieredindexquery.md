---
slug: api-reference/java-api-com-nvidia-cuvs-tieredindexquery
---

# TieredIndexQuery

_Java package: `com.nvidia.cuvs`_

```java
public class TieredIndexQuery
```

TieredIndexQuery holds the search parameters and query vectors to be used
while invoking search. Currently only supports CAGRA index type.

Thread Safety: Each TieredIndexQuery instance should use its own
CuVSResources object that is not shared with other threads. Sharing CuVSResources
between threads can lead to memory allocation errors or JVM crashes.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:23`_

## Public and Protected Members

### getIndexType

```java
public TieredIndexType getIndexType()
```

Gets the index type for this query.

**Returns**

the TieredIndexType

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:58`_

### getCagraSearchParameters

```java
public CagraSearchParams getCagraSearchParameters()
```

Gets the instance of CagraSearchParams initially set.

**Returns**

an instance CagraSearchParams

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:67`_

### getQueryVectors

```java
public float[][] getQueryVectors()
```

Gets the query vector 2D float array.

**Returns**

2D float array

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:76`_

### getMapping

```java
public List<Integer> getMapping()
```

Gets the passed map instance.

**Returns**

a map of ID mappings

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:85`_

### getTopK

```java
public int getTopK()
```

Gets the topK value.

**Returns**

the topK value

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:94`_

### getPrefilter

```java
public BitSet getPrefilter()
```

Gets the prefilter BitSet.

**Returns**

a BitSet object representing the prefilter

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:103`_

### getNumDocs

```java
public long getNumDocs()
```

Gets the number of documents in this index, as used for prefilter.

**Returns**

number of documents as an integer

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:112`_

### getResources

```java
public CuVSResources getResources()
```

Gets the CuVSResources instance for this query.

**Returns**

the CuVSResources instance

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:121`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:126`_

### newBuilder

```java
public static Builder newBuilder(CuVSResources resources)
```

Creates a new Builder instance.

**Parameters**

| Name | Description |
| --- | --- |
| `resources` | the CuVSResources instance to use for this query |

**Returns**

a new Builder instance

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:146`_

## TieredIndexQuery.Builder

```java
public static class Builder
```

Builder helps configure and create an instance of TieredIndexQuery.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:153`_

### Builder

```java
public Builder(CuVSResources resources)
```

Constructor that requires CuVSResources.

Important: The provided CuVSResources instance should not be
shared with other threads. Each thread performing searches should create its own
CuVSResources instance to avoid memory allocation conflicts and potential JVM crashes.

**Parameters**

| Name | Description |
| --- | --- |
| `resources` | the CuVSResources instance to use for this query (must not be shared between threads) |

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:172`_

### withIndexType

```java
public Builder withIndexType(TieredIndexType indexType)
```

Sets the index type for this query.

**Parameters**

| Name | Description |
| --- | --- |
| `indexType` | the index type |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:182`_

### withSearchParams

```java
public Builder withSearchParams(CagraSearchParams cagraSearchParams)
```

Sets the instance of configured CagraSearchParams to be passed for search.

**Parameters**

| Name | Description |
| --- | --- |
| `cagraSearchParams` | an instance of the configured CagraSearchParams to be used for this query |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:194`_

### withQueryVectors

```java
public Builder withQueryVectors(float[][] queryVectors)
```

Registers the query vectors to be passed in the search call.

**Parameters**

| Name | Description |
| --- | --- |
| `queryVectors` | 2D float query vector array |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:205`_

### withMapping

```java
public Builder withMapping(List<Integer> mapping)
```

Sets the instance of mapping to be used for ID mapping.

**Parameters**

| Name | Description |
| --- | --- |
| `mapping` | the ID mapping instance |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:216`_

### withTopK

```java
public Builder withTopK(int topK)
```

Registers the topK value.

**Parameters**

| Name | Description |
| --- | --- |
| `topK` | the topK value used to retrieve the topK results |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:227`_

### withPrefilter

```java
public Builder withPrefilter(BitSet prefilter, int numDocs)
```

Sets a prefilter shared by all queries. Bit `i` set includes dataset vector `i`
in the results; bit `i` clear excludes it. A `BitSet` with no bits set excludes
every vector, so the search returns no results, while a `null` prefilter applies no
filtering.

Known limitation: a filtered search of an index that holds both vectors in its CAGRA
index and vectors added by `extend` that have not been indexed yet can return wrong
results: cuVS filters the latter by the wrong bits, and can return wrong ids and distances.

**Parameters**

| Name | Description |
| --- | --- |
| `prefilter` | the filter, or `null` for no filtering |
| `numDocs` | the number of vectors in the index at the time of the search, including any added by `extend`. cuVS reads one bit per vector, so a smaller value leaves it reading past the end of the filter. Bits at or beyond `numDocs` are ignored. |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:248`_

### build

```java
public TieredIndexQuery build()
```

Builds an instance of TieredIndexQuery.

**Returns**

an instance of TieredIndexQuery

**Throws**

| Type | Description |
| --- | --- |
| `IllegalStateException` | if required parameters are missing |

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/TieredIndexQuery.java:260`_
