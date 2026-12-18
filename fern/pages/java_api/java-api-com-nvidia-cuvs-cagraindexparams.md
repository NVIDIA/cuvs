---
slug: api-reference/java-api-com-nvidia-cuvs-cagraindexparams
---

# CagraIndexParams

_Java package: `com.nvidia.cuvs`_

```java
public class CagraIndexParams
```

Supplemental parameters to build CAGRA Index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:18`_

## Public and Protected Members

### fromHnswParams

```java
public static CagraIndexParams fromHnswParams(long rows, long dim, int M, int efConstruction, HnswHeuristicType heuristic, CuvsDistanceType metric)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:355`_

### fromDataset

```java
public static CagraIndexParams fromDataset(long rows, long dim, long graphDegree, CuvsDistanceType metric, long buildQuality)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:366`_

### getIntermediateGraphDegree

```java
public long getIntermediateGraphDegree()
```

Gets the degree of input graph for pruning.

**Returns**

the degree of input graph

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:377`_

### getGraphDegree

```java
public long getGraphDegree()
```

Gets the degree of output graph.

**Returns**

the degree of output graph

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:386`_

### getVariableGraphDegreeFraction

```java
public double getVariableGraphDegreeFraction()
```

Gets the fraction of the output graph degree that defines the minimum output graph degree.
The default value of 1.0 means the graph has a constant degree.

**Returns**

the variable graph degree fraction, in [0, 1]

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:397`_

### isGuaranteeConnectivity

```java
public boolean isGuaranteeConnectivity()
```

Gets whether the graph build guarantees the graph is connected.

**Returns**

whether MST optimization is used to guarantee graph connectivity

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:407`_

### getCagraGraphBuildAlgo

```java
public CagraGraphBuildAlgo getCagraGraphBuildAlgo()
```

Gets the `CagraGraphBuildAlgo` used to build the index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:414`_

### getNNDescentNumIterations

```java
public long getNNDescentNumIterations()
```

Gets the number of iterations to run if building with
`CagraGraphBuildAlgo.NN_DESCENT`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:422`_

### getCuvsDistanceType

```java
public CuvsDistanceType getCuvsDistanceType()
```

Gets the `CuvsDistanceType` used to build the index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:429`_

### getNumWriterThreads

```java
public int getNumWriterThreads()
```

Gets the number of threads used to build the index.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:436`_

### getCuVSIvfPqParams

```java
public CuVSIvfPqParams getCuVSIvfPqParams()
```

Gets the IVF_PQ parameters.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:443`_

### getCuVSAceParams

```java
public CuVSAceParams getCuVSAceParams()
```

Gets the ACE parameters.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:450`_

### getCuvsCagraGraphBuildAlgo

```java
public CagraGraphBuildAlgo getCuvsCagraGraphBuildAlgo()
```

Gets the CAGRA build algorithm.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:457`_

### toString

```java
@Override public String toString()
```

_Overrides an inherited method._

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:462`_

## CagraIndexParams.CagraGraphBuildAlgo

```java
public enum CagraGraphBuildAlgo
```

Enum that denotes which ANN algorithm is used to build CAGRA graph.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:34`_

**Constants**

| Name | Description |
| --- | --- |
| `AUTO_SELECT(0)` | Select build algorithm automatically |
| `IVF_PQ(1)` | Use IVF-PQ to build all-neighbors knn graph |
| `NN_DESCENT(2)` | Experimental, use NN-Descent to build all-neighbors knn graph |
| `ACE(4)` | Experimental, use ACE (Augmented Core Extraction) to build graph for large datasets. 4 to be consistent with the other interfaces. |

### value

```java
public final int value
```

The value for the enum choice.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:56`_

### of

```java
public static CagraGraphBuildAlgo of(int i)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:66`_

## CagraIndexParams.HnswHeuristicType

```java
public enum HnswHeuristicType
```

A strategy for selecting the graph build parameters based on similar HNSW index
parameters.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:75`_

**Constants**

| Name | Description |
| --- | --- |
| `SIMILAR_SEARCH_PERFORMANCE(0)` | Create a graph that is very similar to an HNSW graph in terms of the number of nodes and search performance. Unlike HNSW, the maximum degree of the graph is not fixed to `2*M`, but is decided according the internal logic (smaller than `2*M`). The edge selection criteria of the two algorithms also differ, so there's always a difference in the performance of the two.<br /><br />This function attempts to produce such a graph that the QPS and recall of the two graphs being searched by HNSW are close for any search parameter combination. The CAGRA-produced graph tends to have a "longer tail" on the low recall side (that is being slightly faster and less precise). |
| `SAME_GRAPH_FOOTPRINT(1)` | Create a graph that has the same binary size as an HNSW graph with the given parameters (graph_degree = 2 * M) while trying to match the search performance as closely as possible.<br /><br />The reference HNSW index and the corresponding from-CAGRA generated HNSW index will NOT produce the same recalls and QPS for the same parameter ef. The graphs are different internally. For the same ef, the from-CAGRA index likely has a slightly higher recall and slightly lower QPS. However, the Recall-QPS curves should be similar (i.e. the points are just shifted along the curve). |

### value

```java
public final int value
```

The value for the enum choice.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:104`_

### of

```java
public static HnswHeuristicType of(int i)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:114`_

## CagraIndexParams.CuvsDistanceType

```java
public enum CuvsDistanceType
```

Enum that denotes how to compute distance.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:122`_

**Constants**

| Name | Description |
| --- | --- |
| `L2Expanded(0)` | evaluate as dist_ij = sum(x_ik^2) + sum(y_ij)^2 - 2*sum(x_ik * y_jk) |
| `L2SqrtExpanded(1)` | same as above, but inside the epilogue, perform square root operation |
| `CosineExpanded(2)` | cosine distance |
| `L1(3)` | L1 distance * |
| `L2Unexpanded(4)` | evaluate as dist_ij += (x_ik - y-jk)^2 * |
| `L2SqrtUnexpanded(5)` | same as above, but inside the epilogue, perform square root operation |
| `InnerProduct(6)` | basic inner product |
| `Linf(7)` | Chebyshev (Linf) distance |
| `Canberra(8)` | Canberra distance |
| `LpUnexpanded(9)` | Generalized Minkowski distance |
| `CorrelationExpanded(10)` | Correlation distance |
| `JaccardExpanded(11)` | Jaccard distance |
| `HellingerExpanded(12)` | Hellinger distance |
| `Haversine(13)` | Haversine distance |
| `BrayCurtis(14)` | Bray-Curtis distance |
| `JensenShannon(15)` | Jensen-Shannon distance |
| `HammingUnexpanded(16)` | Hamming distance |
| `KLDivergence(17)` | KLDivergence |
| `RusselRaoExpanded(18)` | RusselRao |
| `DiceExpanded(19)` | Dice-Sorensen distance |
| `Precomputed(100)` | Precomputed (special value) |

### value

```java
public final int value
```

The value for the enum choice.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:212`_

### of

```java
public static CuvsDistanceType of(int value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:222`_

## CagraIndexParams.CodebookGen

```java
public enum CodebookGen
```

Enum that denotes codebook gen options.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:230`_

**Constants**

| Name | Description |
| --- | --- |
| `PER_SUBSPACE(0)` |  |
| `PER_CLUSTER(1)` |  |

### value

```java
public final int value
```

The value for the enum choice.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:238`_

### of

```java
public static CodebookGen of(int value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:248`_

## CagraIndexParams.CudaDataType

```java
public enum CudaDataType
```

Enum that denotes cuda datatypes.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:256`_

**Constants**

| Name | Description |
| --- | --- |
| `CUDA_R_16F(2)` |  |
| `CUDA_C_16F(6)` |  |
| `CUDA_R_16BF(14)` |  |
| `CUDA_C_16BF(15)` |  |
| `CUDA_R_32F(0)` |  |
| `CUDA_C_32F(4)` |  |
| `CUDA_R_64F(1)` |  |
| `CUDA_C_64F(5)` |  |
| `CUDA_R_4I(16)` |  |
| `CUDA_C_4I(17)` |  |
| `CUDA_R_4U(18)` |  |
| `CUDA_C_4U(19)` |  |
| `CUDA_R_8I(3)` |  |
| `CUDA_C_8I(7)` |  |
| `CUDA_R_8U(8)` |  |
| `CUDA_C_8U(9)` |  |
| `CUDA_R_16I(20)` |  |
| `CUDA_C_16I(21)` |  |
| `CUDA_R_16U(22)` |  |
| `CUDA_C_16U(23)` |  |
| `CUDA_R_32I(10)` |  |
| `CUDA_C_32I(11)` |  |
| `CUDA_R_32U(12)` |  |
| `CUDA_C_32U(13)` |  |
| `CUDA_R_64I(24)` |  |
| `CUDA_C_64I(25)` |  |
| `CUDA_R_64U(26)` |  |
| `CUDA_C_64U(27)` |  |
| `CUDA_R_8F_E4M3(28)` |  |
| `CUDA_R_8F_E5M2(29)` |  |

### value

```java
public final int value
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:317`_

### of

```java
public static CudaDataType of(int value)
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:327`_

## CagraIndexParams.Builder

```java
public static class Builder
```

Builder configures and creates an instance of `CagraIndexParams`.

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:489`_

### Builder

```java
public Builder()
```

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:502`_

### withIntermediateGraphDegree

```java
public Builder withIntermediateGraphDegree(long intermediateGraphDegree)
```

Sets the degree of input graph for pruning.

**Parameters**

| Name | Description |
| --- | --- |
| `intermediateGraphDegree` | degree of input graph for pruning |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:510`_

### withGraphDegree

```java
public Builder withGraphDegree(long graphDegree)
```

Sets the degree of output graph.

**Parameters**

| Name | Description |
| --- | --- |
| `graphDegree` | degree of output graph |

**Returns**

an instance to Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:521`_

### withVariableGraphDegreeFraction

```java
public Builder withVariableGraphDegreeFraction(double variableGraphDegreeFraction)
```

Sets the fraction of the output graph degree that defines the minimum output graph degree,
allowing variable-degree neighbor graphs.

Must be in [0, 1]. The default value of 1.0 disables the variable-degree logic (normal
CAGRA behavior). Values below 1.0 enable variable-degree graphs: the optimize step finds the
minimum detour threshold that covers at least `ceil(graphDegree * fraction)` edges per
node, then lets reverse edges expand the degree further. Unused neighbor slots are padded with
an invalid-neighbor sentinel.

This is intended for the CAGRA-to-HNSW conversion pipeline. Do not use it with CAGRA's
native GPU search.

**Parameters**

| Name | Description |
| --- | --- |
| `variableGraphDegreeFraction` | the fraction of the graph degree, in [0, 1] |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:542`_

### withGuaranteeConnectivity

```java
public Builder withGuaranteeConnectivity(boolean guaranteeConnectivity)
```

Sets whether to use MST optimization to guarantee graph connectivity.

When true, the optimize step keeps the edges of an approximate, degree-constrained minimum
spanning tree of the kNN graph in the output graph. If the kNN graph itself is disconnected,
for example for well separated clusters, nodes outside its largest component are also linked
to that component. Default: false.

**Parameters**

| Name | Description |
| --- | --- |
| `guaranteeConnectivity` | whether to guarantee graph connectivity |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:558`_

### withCagraGraphBuildAlgo

```java
public Builder withCagraGraphBuildAlgo(CagraGraphBuildAlgo cuvsCagraGraphBuildAlgo)
```

Sets the CuvsCagraGraphBuildAlgo to use.

**Parameters**

| Name | Description |
| --- | --- |
| `cuvsCagraGraphBuildAlgo` | the CuvsCagraGraphBuildAlgo to use |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:569`_

### withMetric

```java
public Builder withMetric(CuvsDistanceType cuvsDistanceType)
```

Sets the metric to use.

**Parameters**

| Name | Description |
| --- | --- |
| `cuvsDistanceType` | the `CuvsDistanceType` to use |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:580`_

### withNNDescentNumIterations

```java
public Builder withNNDescentNumIterations(long nnDescentNiter)
```

Sets the Number of Iterations to run if building with
`CagraGraphBuildAlgo.NN_DESCENT`.

**Parameters**

| Name | Description |
| --- | --- |
| `nnDescentNiter` | number of Iterations to run if building with `CagraGraphBuildAlgo.NN_DESCENT` |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:593`_

### withNumWriterThreads

```java
public Builder withNumWriterThreads(int numWriterThreads)
```

Sets the number of writer threads to use for indexing.

This sets the OpenMP thread count for the native build or merge on the calling thread, and
the previous count is restored afterwards. A value of zero or less leaves the calling
thread's OpenMP thread count unchanged. That is the OpenMP default (normally one thread per
core) unless it was set earlier on that thread.

**Parameters**

| Name | Description |
| --- | --- |
| `numWriterThreads` | number of writer threads to use, or zero or less to keep the calling thread's OpenMP thread count |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:610`_

### withCuVSIvfPqParams

```java
public Builder withCuVSIvfPqParams(CuVSIvfPqParams cuVSIvfPqParams)
```

Sets the IVF_PQ index parameters.

**Parameters**

| Name | Description |
| --- | --- |
| `cuVSIvfPqParams` | the IVF_PQ index parameters |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:621`_

### withCuVSAceParams

```java
public Builder withCuVSAceParams(CuVSAceParams cuVSAceParams)
```

Sets the ACE index parameters.

**Parameters**

| Name | Description |
| --- | --- |
| `cuVSAceParams` | the ACE index parameters |

**Returns**

an instance of Builder

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:632`_

### build

```java
public CagraIndexParams build()
```

Builds an instance of `CagraIndexParams`.

**Returns**

an instance of `CagraIndexParams`

_Source: `java/cuvs-java/src/main/java/com/nvidia/cuvs/CagraIndexParams.java:642`_
