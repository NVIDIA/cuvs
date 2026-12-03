---
slug: api-reference/lucene-api-com-nvidia-cuvs-lucene-gpusearchparams
---

# GPUSearchParams

_Java package: `com.nvidia.cuvs.lucene`_

```java
public class GPUSearchParams
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:15`_

## Public and Protected Members

### MIN_WRITER_THREADS

```java
public static final int MIN_WRITER_THREADS = 1
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:34`_

### MAX_WRITER_THREADS

```java
public static final int MAX_WRITER_THREADS = 512
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:35`_

### MIN_INT_GRAPH_DEG

```java
public static final int MIN_INT_GRAPH_DEG = 2
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:36`_

### MAX_INT_GRAPH_DEG

```java
public static final int MAX_INT_GRAPH_DEG = 512
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:37`_

### MIN_GRAPH_DEG

```java
public static final int MIN_GRAPH_DEG = 1
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:38`_

### MAX_GRAPH_DEG

```java
public static final int MAX_GRAPH_DEG = 512
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:39`_

### MIN_NN_DESCENT_NUM_ITERATIONS

```java
public static final int MIN_NN_DESCENT_NUM_ITERATIONS = 1
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:40`_

### MAX_NN_DESCENT_NUM_ITERATIONS

```java
public static final int MAX_NN_DESCENT_NUM_ITERATIONS = 100
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:41`_

### MIN_BUILD_QUALITY

```java
public static final int MIN_BUILD_QUALITY = 0
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:42`_

### DEFAULT_INT_GRAPH_DEGREE

```java
public static final int DEFAULT_INT_GRAPH_DEGREE = 128
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:44`_

### DEFAULT_GRAPH_DEGREE

```java
public static final int DEFAULT_GRAPH_DEGREE = 64
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:45`_

### DEFAULT_CAGRA_GRAPH_BUILD_ALGO

```java
public static final CagraGraphBuildAlgo DEFAULT_CAGRA_GRAPH_BUILD_ALGO
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:46`_

### DEFAULT_INDEX_TYPE

```java
public static final IndexType DEFAULT_INDEX_TYPE
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:48`_

### DEFAULT_WRITER_THREADS

```java
public static final int DEFAULT_WRITER_THREADS = 32
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:49`_

### DEFAULT_STRATEGY

```java
public static final Strategy DEFAULT_STRATEGY
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:50`_

### DEFAULT_CUVS_DISTANCE_TYPE

```java
public static final CuvsDistanceType DEFAULT_CUVS_DISTANCE_TYPE
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:51`_

### DEFAULT_NN_DESCENT_NUM_ITERATIONS

```java
public static final int DEFAULT_NN_DESCENT_NUM_ITERATIONS = 20
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:52`_

### DEFAULT_BUILD_QUALITY

```java
public static final int DEFAULT_BUILD_QUALITY = 7
```

cuVS' own default for the build-quality heuristic input.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:55`_

### DEFAULT_IVF_PQ_PARAMS

```java
public static final Supplier<CuVSIvfPqParams> DEFAULT_IVF_PQ_PARAMS
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:57`_

### getWriterThreads

```java
public int getWriterThreads()
```

Get the cuVS writer threads parameter

**Returns**

cuVS writer threads parameter

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:116`_

### getIntermediateGraphDegree

```java
public int getIntermediateGraphDegree()
```

Get the intermediate graph degree

**Returns**

the graph degree parameter

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:125`_

### getGraphdegree

```java
public int getGraphdegree()
```

Get the graph degree

**Returns**

the graph degree parameter

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:134`_

### getCagraGraphBuildAlgo

```java
public CagraGraphBuildAlgo getCagraGraphBuildAlgo()
```

Get the CAGRA build algorithm parameter value

**Returns**

the CAGRA build algorithm parameter value

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:143`_

### getIndexType

```java
public IndexType getIndexType()
```

Get the index type parameter

**Returns**

the index type parameter

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:152`_

### getCuVSIvfPqParams

```java
public CuVSIvfPqParams getCuVSIvfPqParams()
```

Get the instance of CuVSIvfPqParams

**Returns**

an instance of CuVSIvfPqParams

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:161`_

### getStrategy

```java
public Strategy getStrategy()
```

Get the chosen strategy:

When HEURISTIC [Default] is chosen, the CAGRA build algorithm and its indexing parameters are automatically chosen based on the size of the data set
When CUSTOM is chosen, the build algorithm and its parameters (either defaults or overridden values with the use of With* methods) is used internally

**Returns**

get the chosen `Strategy`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:174`_

### getCuvsDistanceType

```java
public CuvsDistanceType getCuvsDistanceType()
```

Get the cuvs distance type

**Returns**

the distance type

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:183`_

### getnNDescentNumIterations

```java
public int getnNDescentNumIterations()
```

get the number of Iterations to run if building with NN_DESCENT

**Returns**

the number of iterations for NN_DESCENT

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:192`_

### getBuildQuality

```java
public int getBuildQuality()
```

Get the build quality handed to cuVS' build heuristic. Only consulted under the `Strategy#HEURISTIC` strategy.

**Returns**

the build quality

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:202`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:207`_

## GPUSearchParams.Strategy

```java
public static enum Strategy
```

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:17`_

**Constants**

| Name | Description |
| --- | --- |
| `HEURISTIC` | This strategy lets cuVS auto-select the CAGRA build algorithm (and its parameters) for the given dataset.<br /><br />This is the default and the recommended strategy. |
| `CUSTOM` | This is an option when the end-user would want to use custom parameter values.<br /><br />This strategy should only be used under expert guidance. |

## GPUSearchParams.Builder

```java
public static class Builder
```

Builder class for creating an instance of `GPUSearchParams`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:234`_

### withWriterThreads

```java
public Builder withWriterThreads(int writerThreads)
```

Set the number of cuVS writer threads while building the index
Valid range - Minimum: `MIN_WRITER_THREADS`, Maximum: `MAX_WRITER_THREADS`
Default value - `DEFAULT_WRITER_THREADS`

**Parameters**

| Name | Description |
| --- | --- |
| `writerThreads` | the number of cuVS writer threads |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:255`_

### withIntermediateGraphDegree

```java
public Builder withIntermediateGraphDegree(int intermediateGraphDegree)
```

Set the intermediate graph degree to use while building CAGRA index
Valid range - Minimum: `MIN_INT_GRAPH_DEG`, Maximum: `MAX_INT_GRAPH_DEG`
Default value - `DEFAULT_INT_GRAPH_DEGREE`

**Parameters**

| Name | Description |
| --- | --- |
| `intermediateGraphDegree` | the intermediate graph degree parameter |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:268`_

### withGraphDegree

```java
public Builder withGraphDegree(int graphDegree)
```

Set the graph degree to use while building CAGRA index
Valid range - Minimum: `MIN_GRAPH_DEG`, Maximum: `MAX_GRAPH_DEG`
Default value - `DEFAULT_GRAPH_DEGREE`

**Parameters**

| Name | Description |
| --- | --- |
| `graphDegree` | the graph degree parameter |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:281`_

### withCagraGraphBuildAlgo

```java
public Builder withCagraGraphBuildAlgo(CagraGraphBuildAlgo cagraGraphBuildAlgo)
```

Set the CAGRA build algorithm.
Cannot be null, defaults to NN_DESCENT

**Parameters**

| Name | Description |
| --- | --- |
| `cagraGraphBuildAlgo` | the CAGRA build algorithm to use |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:293`_

### withIndexType

```java
public Builder withIndexType(IndexType indexType)
```

Set the type of index to build - CAGRA, BRUTEFORCE, or both.
Cannot be null, defaults to CAGRA

**Parameters**

| Name | Description |
| --- | --- |
| `indexType` | the type of index to build |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:305`_

### withCuVSIvfPqParams

```java
public Builder withCuVSIvfPqParams(CuVSIvfPqParams cuVSIvfPqParams)
```

Set the instance of `CuVSIvfPqParams`

**Parameters**

| Name | Description |
| --- | --- |
| `cuVSIvfPqParams` |  |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:316`_

### withStrategy

```java
public Builder withStrategy(Strategy strategy)
```

Set the chosen strategy:

When HEURISTIC [Default] is chosen, the CAGRA build algorithm and its indexing parameters are automatically chosen based on the size of the data set
When CUSTOM is chosen, the build algorithm and its parameters (either defaults or overridden values with the use of With* methods) is used internally

Valid options - HEURISTIC, CUSTOM
Default value - HEURISTIC

**Parameters**

| Name | Description |
| --- | --- |
| `strategy` | , the strategy to choose |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:333`_

### withCuvsDistanceType

```java
public Builder withCuvsDistanceType(CuvsDistanceType cuvsDistanceType)
```

Set the CuvsDistanceType

**Parameters**

| Name | Description |
| --- | --- |
| `cuvsDistanceType` | the CuvsDistanceType to set |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:344`_

### withNNDescentNumIterations

```java
public Builder withNNDescentNumIterations(int nnDescentNumIterations)
```

Set the number of Iterations to run if building with NN_DESCENT

Valid range - Minimum: `MIN_NN_DESCENT_NUM_ITERATIONS`, Maximum: `MAX_NN_DESCENT_NUM_ITERATIONS`
Default value - `DEFAULT_NN_DESCENT_NUM_ITERATIONS`

**Parameters**

| Name | Description |
| --- | --- |
| `nnDescentNumIterations` | number of merge workers to set |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:358`_

### withBuildQuality

```java
public Builder withBuildQuality(int buildQuality)
```

Set the build quality cuVS applies when deriving the build algorithm's parameters. Higher
values trade build cost for graph quality.

Only consulted under the `Strategy#HEURISTIC` strategy.

Valid range - Minimum: `MIN_BUILD_QUALITY`, unbounded above. cuVS documents any value
as valid, with values below 20 being the most practical.
Default value - `DEFAULT_BUILD_QUALITY`

**Parameters**

| Name | Description |
| --- | --- |
| `buildQuality` | the build quality to set |

**Returns**

instance of `Builder`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:376`_

### build

```java
public GPUSearchParams build()
```

Creates and returns an instance of `GPUSearchParams`

**Returns**

instance of `GPUSearchParams`

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUSearchParams.java:420`_
