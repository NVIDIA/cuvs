---
slug: api-reference/lucene-api-com-nvidia-cuvs-lucene-gpuknnfloatvectorquery
---

# GPUKnnFloatVectorQuery

_Java package: `com.nvidia.cuvs.lucene`_

```java
public class GPUKnnFloatVectorQuery extends KnnFloatVectorQuery
```

Extends `KnnFloatVectorQuery` for GPU-only search.

When all index segments use `CuVS2510GPUVectorsReader`, `rewrite` delegates a
single multi-partition search to cuVS, passing one Lucene segment per cuVS partition. cuVS
runs the per-partition CAGRA searches, applies distance post-processing, and performs the
cross-partition top-k merge internally; the returned arrays are mapped to Lucene doc IDs on
the host. The effective CAGRA algorithm (SINGLE_CTA or MULTI_CTA) is selected by cuVS
based on `searchAlgo` and `itopk_size`, with MULTI_CTA handling k beyond
SINGLE_CTA's per-partition cap.

If the query has an explicit `filter`, or if any segment carries live-document deletes,
the acceptance mask (filter ∩ liveDocs) is packed into one `FilterBitsetHandle` per segment
and passed as that partition's filter. The host-side packed arrays are cached per unique
(filter, single-segment reader key, field) triple via `FilterBitsetCache`; the device
upload is cached inside the handle itself across threads.

Falls back to the standard per-segment Lucene path when the optimized path cannot be
applied: mixed segment types, a missing CAGRA index for the field on any segment, or segments
whose built CAGRA graphs differ in degree (a single multi-partition request requires a uniform
graph degree, and a small segment can have its degree truncated at build time).

It also falls back whenever an explicit `filter` is selective enough that Lucene would
answer the query exactly. `org.apache.lucene.search.KnnFloatVectorQuery` guarantees that a
filter leaving no more than `perLeafTopK` candidates in a segment is served by an exact
scan rather than by the approximate index, and that a segment yielding fewer than `perLeafTopK` approximate hits while holding more candidates is re-run exactly. `perLeafTopK` is `k` on Lucene 10.2; since 10.3 it is the segment's expected share of the
top `k` plus a margin, often more than `k` but less for large `k` and many
segments. The query falls back to Lucene's per-leaf path, which applies both rules and still
runs this query's GPU `approximateSearch` wherever an approximate search is allowed,
whenever a segment has at least one but no more than `k` or `perLeafTopK`
candidates, whichever is larger, or the merged result has fewer than `k` hits although
enough candidates pass the filter. The multi-partition search returns only the merged top `k`, so for the other segments it checks only that count, not Lucene's second rule per segment.

On that per-leaf path, since Lucene 10.3, a filtered segment search must return as many hits as
Lucene expects from the segment, which can exceed `k`. A segment with only a CAGRA index
returns at most 1024 hits, or 512 with SINGLE_CTA; when Lucene expects more, the segment is
searched exactly on the CPU instead, which a brute force index avoids.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:91`_

## Public and Protected Members

### MIN_ITOPK

```java
public static final int MIN_ITOPK = 1
```

Smallest supported CAGRA intermediate-result count.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:94`_

### MAX_ITOPK

```java
public static final int MAX_ITOPK
```

Largest intermediate-result count representable by the public Java API.

This is a representational limit only. It is emphatically not a supported maximum: values
anywhere near it are rejected by native CAGRA in practice. Native CAGRA sizes internal
traversal hash tables from a combination of itopk_size, search_width, max_iterations, and
(for MULTI_CTA, which `AUTO` typically selects for a single query unless there are
enough partitions to use SINGLE_CTA) the graph degree and dataset size, none of which are
all known at query-construction time, so this class does not attempt to replicate that sizing
logic.

Moderately oversized combinations are rejected by native CAGRA with a clear exception (see
`Utils.handleThrowable`). Very large values are not: above roughly 1e9, native CAGRA's
hash-table sizing loop fails to terminate and the search hangs instead of returning an error.
See #2523. Callers should treat
itopk_size as bounded by what their algorithm and dataset actually support, not by this
constant.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:114`_

### MAX_SINGLE_CTA_ITOPK

```java
public static final int MAX_SINGLE_CTA_ITOPK = 512
```

Largest intermediate-result count supported by CAGRA's SINGLE_CTA search algorithm.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:117`_

### MIN_SEARCH_WIDTH

```java
public static final int MIN_SEARCH_WIDTH = 1
```

Smallest supported number of CAGRA search entry points.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:120`_

### MAX_SEARCH_WIDTH

```java
public static final int MAX_SEARCH_WIDTH = 4_194_303
```

Largest search width that keeps CAGRA's result buffer within its unsigned 32-bit indexing
limit at the maximum graph degree and aligned `MAX_ITOPK`.

This bound alone does not guarantee a given (iTopK, searchWidth) pair is supported: as
with `MAX_ITOPK`, native CAGRA may still reject a combination that exceeds its
traversal hash table's capacity (e.g. the MULTI_CTA path that `AUTO` typically selects
for a single query unless there are enough partitions to use SINGLE_CTA), since that capacity
also depends on max_iterations, graph degree, and dataset size, which are not known here.

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:132`_

### GPUKnnFloatVectorQuery

```java
public GPUKnnFloatVectorQuery(String field, float[] target, int k, Query filter, int iTopK, int searchWidth)
```

Initializes `GPUKnnFloatVectorQuery` with `CagraSearchParams.SearchAlgo.AUTO`,
and max_iterations auto-selected (0).

**Parameters**

| Name | Description |
| --- | --- |
| `field` | the vector field name |
| `target` | the query vector |
| `k` | the number of nearest neighbors to return |
| `filter` | optional pre-filter query |
| `iTopK` | CAGRA itopk_size parameter |
| `searchWidth` | CAGRA search_width parameter |

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:151`_

### GPUKnnFloatVectorQuery

```java
public GPUKnnFloatVectorQuery(String field, float[] target, int k, Query filter, int iTopK, int searchWidth, int threadBlockSize, int maxIterations, CagraSearchParams.SearchAlgo searchAlgo)
```

Initializes `GPUKnnFloatVectorQuery`.

**Parameters**

| Name | Description |
| --- | --- |
| `field` | the vector field name |
| `target` | the query vector |
| `k` | the number of nearest neighbors to return |
| `filter` | optional pre-filter query |
| `iTopK` | CAGRA itopk_size parameter |
| `searchWidth` | CAGRA search_width parameter |
| `threadBlockSize` | CAGRA thread_block_size (0 = auto, or 64, 128, 256, 512, 1024) |
| `maxIterations` | nonnegative CAGRA max_iterations (0 = auto) |
| `searchAlgo` | CAGRA search algorithm |

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:169`_

### rewrite

```java
@Override public Query rewrite(IndexSearcher indexSearcher) throws IOException
```

_Overrides an inherited method._

_Source: `java/cuvs-lucene/src/main/java/com/nvidia/cuvs/lucene/GPUKnnFloatVectorQuery.java:233`_

### getKnnCollectorManager

```java
@Override protected KnnCollectorManager getKnnCollectorManager(int k, IndexSearcher searcher)
```

Returns a manager that is not optimistic. Since Lucene 10.3, `rewrite` searches again,
expecting more hits, every segment whose hits all beat the global top-k when the manager is
optimistic. `approximateSearch` does not use the manager, so that second search would
only repeat the first one.

_Source: `java/cuvs-lucene/compat/knn-float-vector-query-103-acceptdocs/src/main/java/com/nvidia/cuvs/lucene/CompatKnnFloatVectorQuery.java:90`_

### approximateSearch

```java
// Since Lucene 10.3
@Override protected TopDocs approximateSearch(LeafReaderContext context, AcceptDocs acceptDocs, int visitedLimit, KnnCollectorManager knnCollectorManager) throws IOException
// Lucene 10.2
@Override protected TopDocs approximateSearch(LeafReaderContext context, Bits acceptDocs, int visitedLimit, KnnCollectorManager knnCollectorManager) throws IOException
```

_Overrides an inherited method._

_Source: `java/cuvs-lucene/compat/knn-float-vector-query-103-acceptdocs/src/main/java/com/nvidia/cuvs/lucene/CompatKnnFloatVectorQuery.java:98`_
