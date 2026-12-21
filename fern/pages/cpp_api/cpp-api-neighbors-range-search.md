---
slug: api-reference/cpp-api-neighbors-range-search
---

# Range Search

_Source header: `cuvs/neighbors/range_search.hpp`_

## Range search: common types

<a id="neighbors-range-status"></a>
### neighbors::range_status

Per-query outcome of a range search (one byte per query, optional output).

```cpp
enum class range_status : uint8_t {
  complete = 0,
  overflow = 1,
  incomplete = 2,
  truncated = 3
};
```

**Values**

| Name | Value |
| --- | --- |
| `complete` | `0` |
| `overflow` | `1` |
| `incomplete` | `2` |
| `truncated` | `3` |
