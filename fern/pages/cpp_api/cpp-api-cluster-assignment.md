---
slug: api-reference/cpp-api-cluster-assignment
---

# Assignment

_Source header: `cuvs/cluster/assignment.hpp`_

## Nearest-centroid assignment backends

<a id="cluster-ivf-assignment-params"></a>
### cluster::ivf_assignment_params

Parameters of the IVF-based (approximate) nearest-centroid assignment.

An approximate (ANN) assignment that runs an IVF-Flat style search over the centroids with k = 1. The centroids are held in a regular `ivf_flat::index` (about sqrt(n_centroids) lists, built by balanced k-means). Each vector scores the list centers, probes its `n_probes` best lists and takes the best centroid among them. Unlike a per-query IVF-Flat search, the work is organized by list: the vectors are bucketed by the lists they probe, and each list is scored against its centroids with one fused tensor-core kernel (TF32) that reads the index's lists in place. Where that kernel cannot run (a device older than sm_80, or a build without sm_80+ code), each call instead unpacks the lists to a row-major copy, synchronizes the stream and scores one GEMM per list, which is slower; count on this when estimating the cost of reusing an index. The per-vector cost is about (n_lists + n_probes * n_centroids / n_lists) * dim multiply-adds, versus n_centroids * dim for an exhaustive scan, so it pays off when there are many centroids. The result is approximate: a vector whose nearest centroid lies in a list it does not probe gets the best centroid among the lists it does probe. Probing every list (`n_probes >= n_lists`) is exhaustive and gains nothing: the method is meant for `n_probes` much smaller than the number of lists. The data must have a dimension divisible by 4.

The gain grows with the number of centroids: it is roughly break-even around a few tens of thousands of centroids and grows steadily beyond that, while fewer centroids favor the exhaustive scan. With the default 16 probes the labels agree with the exhaustive scan's for well over 99% of the vectors up to several hundred thousand centroids, and a little less beyond that; raise `n_probes` for a tighter match. The gain and the agreement depend on the data, the batch size and the GPU, so benchmark on yours. The speed comparison assumes an index shared by many calls (see `index`), not one built per call.

```cpp
struct ivf_assignment_params {
  uint32_t n_lists;
  uint32_t kmeans_n_iters;
  uint32_t n_probes;
  const cuvs::neighbors::ivf_flat::index<float, int64_t>* index;
};
```

**Fields**

| Name | Type | Description |
| --- | --- | --- |
| `n_lists` | `uint32_t` | Number of lists. 0 means round(sqrt(n_centroids)). Only used when building an index. |
| `kmeans_n_iters` | `uint32_t` | Balanced k-means iterations used to group the centroids. Only used when building. |
| `n_probes` | `uint32_t` | Lists probed per vector (clamped to the index's number of lists). 0 selects 16, a rule of thumb rather than an accuracy guarantee. Used on every call. |
| `index` | [`const cuvs::neighbors::ivf_flat::index<float, int64_t>*`](/api-reference/cpp-api-neighbors-ivf-flat#neighbors-ivf-flat-index) | Optional prebuilt index over the centroids, not owned (must outlive the call). If null, an index is built from the centroids on every call and discarded. To reuse one across calls, build it once with `ivf_flat::build` over the centroid matrix (so that the source id of each row is its row number, which is what the labels are) and the metric of the assignment, or with `ivf_pq::build_ivf_assignment_index` for the cluster centers of an IVF-PQ index. When set, `n_lists` and `kmeans_n_iters` are ignored, and the number of centroids, the dimension and the metric must match the call (else it throws). That the index was built from the very same centroid values is the caller's responsibility and is not checked: with a mismatched index the labels are wrong without any error. The index is only read, so it may be shared by concurrent calls, but it must not be extended or destroyed while a call is running. |

<a id="assignment-params"></a>
### assignment_params

Selects how vectors are assigned to their nearest centroid.

```cpp
using assignment_params = std::variant<ivf_assignment_params>;
```
