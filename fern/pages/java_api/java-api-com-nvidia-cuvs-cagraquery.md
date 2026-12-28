---
slug: api-reference/java-api-com-nvidia-cuvs-cagraquery
---

# CagraQuery

_Java package: `com.nvidia.cuvs`_

```java
public class CagraQuery
```

CagraQuery holds the CagraSearchParams and the query vectors to be used while
invoking search.

Thread Safety: Each CagraQuery instance should use its own
CuVSResources object that is not shared with other threads. Sharing CuVSResources
between threads can lead to memory allocation errors or JVM crashes.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:21`_

## Public and Protected Members

### getCagraSearchParameters

```java
public CagraSearchParams getCagraSearchParameters()
```

Gets the instance of CagraSearchParams initially set.

**Returns**

an instance CagraSearchParams

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:67`_

### getQueryVectors

```java
public CuVSMatrix getQueryVectors()
```

Gets the query vector matrix.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:74`_

### getMapping

```java
public LongToIntFunction getMapping()
```

Gets the function mapping ordinals (neighbor IDs) to custom user IDs

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:81`_

### getTopK

```java
public int getTopK()
```

Gets the topK value.

**Returns**

the topK value

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:90`_

### getPrefilter

```java
public BitSet getPrefilter()
```

Gets the prefilter BitSet.

**Returns**

a BitSet object representing the prefilter

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:99`_

### getNumDocs

```java
public int getNumDocs()
```

Gets the number of documents in this index, as used for prefilter

**Returns**

number of documents as an integer

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:108`_

### getResources

```java
public CuVSResources getResources()
```

Gets the CuVSResources instance for this query.

**Returns**

the CuVSResources instance

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:117`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:122`_

## CagraQuery.Builder

```java
public static class Builder
```

Builder helps configure and create an instance of CagraQuery.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:137`_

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

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:156`_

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

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:167`_

### withQueryVectors

```java
public Builder withQueryVectors(CuVSMatrix queryVectors)
```

Registers the query vectors to be passed in the search call.

**Parameters**

| Name | Description |
| --- | --- |
| `queryVectors` | 2D query vector array |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:178`_

### withMapping

```java
public Builder withMapping(LongToIntFunction mapping)
```

Sets the function used to map ordinals (neighbor IDs) to custom user IDs

**Parameters**

| Name | Description |
| --- | --- |
| `mapping` | a function mapping ordinals (neighbor IDs) to custom user IDs |

**Returns**

an instance of this Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:189`_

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

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:200`_

### withPrefilter

```java
public Builder withPrefilter(BitSet prefilter, int numDocs)
```

Sets a prefilter shared by all queries in this `CagraQuery`. Bit `i` set
includes dataset vector `i` in the results; bit `i` clear excludes it. A
`BitSet` with no bits set excludes every vector, so the search returns no results,
while a `null` prefilter applies no filtering.

**Parameters**

| Name | Description |
| --- | --- |
| `prefilter` | the filter, or `null` for no filtering |
| `numDocs` | the number of vectors the filter covers. The search throws `IllegalArgumentException` if it is smaller than the number of vectors in the index. Bits at or beyond `numDocs` are ignored. |

**Returns**

this `Builder` instance

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:217`_

### build

```java
public CagraQuery build()
```

Builds an instance of CuVSQuery.

**Returns**

an instance of CuVSQuery

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraQuery.java:228`_
