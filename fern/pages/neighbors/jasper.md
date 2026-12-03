# Jasper

Jasper is an updatable GPU graph index for approximate nearest-neighbor search. Like CAGRA and Vamana, it connects every vector to nearby vectors and searches by walking that graph. Unlike them, it supports inserting and deleting vectors in place: new vectors are wired into the existing graph, and deleted vectors are removed from search immediately and later repaired out of the graph and reclaimed, without a rebuild.

Jasper works well when vectors arrive and expire continuously and you want to keep a single GPU index current instead of periodically rebuilding it.

This first release supports fp16 data, `uint32_t` IDs, the `L2Expanded` and `InnerProduct` metrics, device memory, and the C++ API.

## Example API Usage

[C++ API](/api-reference/cpp-api-neighbors-jasper)

### Building and searching an index

```cpp
#include <cuvs/neighbors/jasper.hpp>

using namespace cuvs::neighbors;

raft::device_resources res;

// dataset: device matrix [n_rows, dim] of half. Row i gets stable ID i.
jasper::index_params index_params;
index_params.graph_degree = 64;
auto index = jasper::build(res, index_params, raft::make_const_mdspan(dataset.view()));

// queries: [n_queries, dim]; neighbors and distances: [n_queries, k]
jasper::search_params search_params;
search_params.beam_width = 64;
jasper::search(res, search_params, index, raft::make_const_mdspan(queries.view()),
               neighbors.view(), distances.view());
```

### Inserting vectors

```cpp
// new_vectors: [n_new, dim]; new_ids receives the stable IDs assigned to them.
auto new_ids = raft::make_device_vector<uint32_t, int64_t>(res, n_new);
jasper::extend(res, jasper::extend_params{}, raft::make_const_mdspan(new_vectors.view()),
               new_ids.view(), &index);
```

### Deleting vectors

```cpp
// ids_to_remove: device vector of stable IDs.
jasper::remove(res, raft::make_const_mdspan(ids_to_remove.view()), &index);  // hidden from search now
jasper::consolidate(res, jasper::consolidate_params{}, &index);               // repair the graph
jasper::compact(res, &index);                                                 // reclaim the slots
```

### Serializing an index

```cpp
jasper::serialize(res, "index.jasper", index);

jasper::index<half, uint32_t> loaded(res);
jasper::deserialize(res, "index.jasper", &loaded);
```

## How Jasper works

**Build.** Jasper inserts the dataset in batches whose size starts at one vector and doubles up to `max_batch_size`. For each batch it runs a beam search from the entry point to find candidate neighbors, robust-prunes them into each vector's edge list (as in Vamana), and then merges the reverse edges into their targets' edge lists, pruning those too. As in Vamana, the first pass uses alpha 1.0 and a second pass re-inserts every vector into the finished graph with the configured `alpha`, merging the new candidates with its existing edges.

**Extend.** New vectors go through the same search-and-prune procedure against the current graph. The index owns its storage and grows it geometrically when it runs out of room, so `extend` does not need the caller to supply the old dataset.

**Delete.** Deletion has three steps, which you can schedule independently:

1. `remove` sets a tombstone bit per vector. Search never returns removed vectors from then on, but still routes through them, so recall stays close to that of the full graph.
2. `consolidate` repairs the graph. For every live vector with an edge to a removed vector, the removed vector's live neighbors become candidate edges and are robust-pruned in (as in FreshDiskANN). Afterwards no live vector points at a removed one.
3. `compact` moves live vectors from the end of the slot range into the holes left by removed ones, so the index occupies exactly as many slots as it has live vectors.

**Stable IDs.** Every vector keeps the ID that `build` or `extend` assigned it, and `search` returns those IDs. `compact` moves vectors between slots but never changes their IDs, and IDs are never reused.

## Guarantees and limitations

- Removed vectors are excluded from every search that starts after `remove` is enqueued.
- Updates (`extend`, `remove`, `consolidate`, `compact`) must not run concurrently with each other or with searches on the same index; the caller synchronizes. Concurrent searches are safe.
- `remove` throws, and leaves the index unchanged, if an ID was never assigned, is already removed, or appears twice.
- Filtered and removed vectors still guide the graph walk. With a very selective filter or many unconsolidated removals, a search can return fewer than `k` results; the missing entries are `std::numeric_limits<uint32_t>::max()`.
- An index holds at most 2^31 - 1 slots, and at most 2^32 - 2 IDs are ever assigned.

## When to use Jasper

Use Jasper when the dataset changes while it is being served. If the dataset is static, CAGRA is the more mature choice and supports more data types, metrics, and languages. If you need DiskANN-compatible files, use Vamana.

## Configuration parameters

### Build parameters

| Name | Default | Description |
| --- | --- | --- |
| `graph_degree` | 64 | Maximum out-degree, 16, 32 or 64. Larger degrees give higher recall and use more memory. |
| `build_beam_width` | 128 | Beam width of the searches run during insertion, 16 to 192. Larger values give a better graph and a slower build; past 128 the gain is small. `extend_params::beam_width` should normally match it. |
| `alpha` | 1.2 | Robust-prune factor. Values above 1.0 keep longer edges, which helps the graph walk. |
| `build_passes` | 2 | Construction passes, as in Vamana. With 2, the first pass uses alpha 1.0 and the second re-inserts every vector with `alpha`. 1 builds in a single pass with `alpha`, about twice as fast, with a lower-quality graph. |
| `max_batch_size` | 0 (auto) | Largest insertion batch. Larger batches build faster; above about 10% of the dataset they also give a slightly worse graph. Auto is 10% of the dataset (at least 1024). Any value is reduced so the batch workspace fits in 1/8 of the device memory. |
| `initial_capacity` | 0 | Slots to allocate up front so that later `extend` calls do not grow the storage. |

### Search parameters

| Name | Default | Description |
| --- | --- | --- |
| `beam_width` | 64 | Candidates kept during the walk; at least `k`, at most 1983. This is the main recall/throughput knob. |
| `max_iterations` | 0 | Limit on nodes expanded per query; 0 runs until the beam converges. |

## Tuning

Start with `graph_degree = 64`, `alpha = 1.2`, and the default build beam width, then sweep the search `beam_width` to reach the recall you need. Lower `graph_degree` to save memory and build time. Call `consolidate` when removals reach a meaningful fraction of the index (Jasper's own default is 10% of live vectors), and `compact` when the reclaimed memory matters.

## Memory footprint

Each slot uses

```
2 * padded_dim + 6 * graph_degree + 5 bytes  (+ 1 bit of tombstone)
```

where `padded_dim` is `dim` rounded up to a multiple of 8: the fp16 vector, 4-byte neighbor IDs and 2-byte (bfloat16) edge distances, a degree byte, and the stable ID. Memory is allocated for `capacity()` slots, which grows geometrically on `extend` and is not released by `compact`.

## References

Jasper is described in H. McCoy, Z. Wang, and P. Pandey, [GPU-Accelerated ANNS: Quantized for Speed, Built for Change](https://arxiv.org/abs/2601.07048), VLDB 2026. The original implementation is at [saltsystemslab/Jasper](https://github.com/saltsystemslab/Jasper).
