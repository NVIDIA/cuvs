/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cagra_merge_scaffold_shared_kernels.hpp"
#include <algorithm>
#include <cub/warp/warp_reduce.cuh>
#include <cuda_fp16.h>
#include <limits>

namespace cuvs::neighbors::cagra::detail::merge_scaffold {

// These PODs cross the CUDA boundary; keep their definitions identical to cagra_merge_scaffold.cuh.
struct partition_membership {
  uint32_t id         = 0;
  uint16_t occurrence = 0;
  uint16_t padding    = 0;
};
/** Describes a contiguous tile of a parent partition to assign to child leaders. */
struct assignment_tile {
  int64_t input_start     = 0;
  int64_t group_start     = 0;
  int64_t group_size      = 0;
  int64_t output_start    = 0;
  int32_t rows            = 0;
  int32_t leader_count    = 0;
  uint32_t child_key_base = 0;
  uint32_t leader_offset  = 0;
};

/** Describes a completed parent partition copied unchanged into the next split level. */
struct carry_span {
  int64_t input_start  = 0;
  int64_t output_start = 0;
  int32_t rows         = 0;
  uint32_t child_key   = 0;
};
namespace {
inline constexpr uint32_t MAX_LEAF_SIZE      = 256;
inline constexpr int MAX_LEAF_DEGREE         = 8;
inline constexpr int THREADS_PER_BLOCK       = 256;
inline constexpr int MAX_STRIDED_GRID_BLOCKS = 1 << 20;
/** Warps per block in the one-row-per-warp kernels; their launch geometry derives from this. */
inline constexpr int ROW_WARPS_PER_BLOCK = 4;

/** Grid size for the grid-stride kernels: blocks of THREADS_PER_BLOCK covering `items`, capped so
 * oversized workloads loop within resident threads instead. */
inline auto ceil_div(int64_t a, int64_t b) -> int64_t { return (a + b - 1) / b; }

inline auto strided_grid_size(int64_t items) -> int
{
  return static_cast<int>(
    std::min<int64_t>(ceil_div(items, THREADS_PER_BLOCK), MAX_STRIDED_GRID_BLOCKS));
}
__global__ void initialize_root_memberships_kernel(partition_membership* memberships, int64_t rows)
{
  int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row < rows) { memberships[row] = {static_cast<uint32_t>(row), uint16_t{0}, uint16_t{0}}; }
}

__global__ void carry_completed_parents_kernel(partition_membership const* input,
                                               carry_span const* spans,
                                               partition_membership* output,
                                               uint32_t* output_keys)
{
  auto span = spans[blockIdx.x];
  for (int row = threadIdx.x; row < span.rows; row += blockDim.x) {
    output[span.output_start + row]      = input[span.input_start + row];
    output_keys[span.output_start + row] = span.child_key;
  }
}

__global__ void materialize_tile_distances_kernel(float* dots,
                                                  int batch_size,
                                                  int tile_rows,
                                                  int padded_leaders,
                                                  float const* norms,
                                                  uint32_t const* leader_ids,
                                                  partition_membership const* input_memberships,
                                                  assignment_tile const* tiles)
{
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t total  = static_cast<int64_t>(batch_size) * tile_rows * padded_leaders;
  for (; linear < total; linear += stride) {
    int leader     = static_cast<int>(linear % padded_leaders);
    int row        = static_cast<int>((linear / padded_leaders) % tile_rows);
    int batch      = static_cast<int>(linear / (static_cast<int64_t>(padded_leaders) * tile_rows));
    auto tile      = tiles[batch];
    float distance = std::numeric_limits<float>::infinity();
    if (row < tile.rows && leader < tile.leader_count) {
      auto membership = input_memberships[tile.input_start + row];
      auto leader_id =
        leader_ids[static_cast<int64_t>(batch) * padded_leaders + static_cast<int64_t>(leader)];
      distance = fmaxf(0.0f, norms[membership.id] + norms[leader_id] - 2.0f * dots[linear]);
    }
    dots[linear] = distance;
  }
}

__global__ void emit_tile_assignments_kernel(int const* selected_leaders,
                                             int batch_size,
                                             int tile_rows,
                                             int fanout,
                                             int occurrence_stride,
                                             partition_membership const* input_memberships,
                                             assignment_tile const* tiles,
                                             uint32_t* output_keys,
                                             partition_membership* output_memberships)
{
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t total  = static_cast<int64_t>(batch_size) * tile_rows;
  for (; linear < total; linear += stride) {
    int row   = static_cast<int>(linear % tile_rows);
    int batch = static_cast<int>(linear / tile_rows);
    auto tile = tiles[batch];
    if (row >= tile.rows) { continue; }

    auto membership       = input_memberships[tile.input_start + row];
    int64_t output_base   = tile.output_start + static_cast<int64_t>(row) * fanout;
    int64_t selected_base = linear * fanout;
    for (int rank = 0; rank < fanout; ++rank) {
      auto leader = static_cast<uint32_t>(selected_leaders[selected_base + rank]);
      output_keys[output_base + rank]        = tile.child_key_base + leader;
      output_memberships[output_base + rank] = {
        membership.id,
        static_cast<uint16_t>(membership.occurrence + rank * occurrence_stride),
        uint16_t{0}};
    }
  }
}

__global__ void initialize_self_scaffold_kernel(uint32_t* graph,
                                                int64_t rows,
                                                int64_t graph_degree,
                                                int64_t scaffold_offset,
                                                int64_t scaffold_degree)
{
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t total  = rows * scaffold_degree;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (; linear < total; linear += stride) {
    int64_t row                                          = linear / scaffold_degree;
    int64_t column                                       = linear % scaffold_degree;
    graph[row * graph_degree + scaffold_offset + column] = static_cast<uint32_t>(row);
  }
}

__global__ void leaf_gram_knn_kernel(float const* gram,
                                     partition_membership const* memberships,
                                     uint32_t const* origins,
                                     uint32_t const* leaf_starts,
                                     uint32_t const* leaf_counts,
                                     uint32_t const* leaf_strides,
                                     int64_t leaf_offset,
                                     int64_t leaf_count,
                                     int leaf_size,
                                     int leaf_degree,
                                     int64_t graph_degree,
                                     int64_t scaffold_offset,
                                     uint32_t* graph)
{
  int64_t local_leaf = blockIdx.x;
  if (local_leaf >= leaf_count) { return; }
  int64_t leaf         = leaf_offset + local_leaf;
  uint32_t start       = leaf_starts[leaf];
  uint32_t leaf_stride = leaf_strides[leaf];
  int leaf_n           = static_cast<int>(leaf_counts[leaf]);
  if (leaf_n <= 1 || leaf_n > MAX_LEAF_SIZE) { return; }

  __shared__ partition_membership records[MAX_LEAF_SIZE];
  __shared__ uint32_t leaf_origins[MAX_LEAF_SIZE];
  for (int i = threadIdx.x; i < leaf_n; i += blockDim.x) {
    records[i]      = memberships[start + static_cast<uint32_t>(i) * leaf_stride];
    leaf_origins[i] = origins[records[i].id];
  }
  __syncthreads();

  int u = threadIdx.x;
  if (u >= leaf_n) { return; }
  float top_d[MAX_LEAF_DEGREE];
  uint16_t top_v[MAX_LEAF_DEGREE];
  for (int t = 0; t < leaf_degree; ++t) {
    top_d[t] = std::numeric_limits<float>::max();
    top_v[t] = std::numeric_limits<uint16_t>::max();
  }

  int64_t gram_base = local_leaf * leaf_size * leaf_size;
  float norm_u      = gram[gram_base + u * leaf_size + u];
  for (int v = 0; v < leaf_n; ++v) {
    if (u == v || leaf_origins[u] == leaf_origins[v] || records[u].id == records[v].id) {
      continue;
    }
    float norm_v   = gram[gram_base + v * leaf_size + v];
    float dot      = gram[gram_base + v * leaf_size + u];
    float distance = norm_u + norm_v - 2.0f * dot;
    if (isfinite(distance)) { distance = fmaxf(0.0f, distance); }
    int worst = 0;
    for (int t = 1; t < leaf_degree; ++t) {
      if (top_d[t] > top_d[worst] || (top_d[t] == top_d[worst] && top_v[t] > top_v[worst])) {
        worst = t;
      }
    }
    if (distance < top_d[worst] ||
        (distance == top_d[worst] && records[v].id < records[top_v[worst]].id)) {
      top_d[worst] = distance;
      top_v[worst] = static_cast<uint16_t>(v);
    }
  }

  int selected = 0;
  for (int t = 0; t < leaf_degree; ++t) {
    bool valid = top_v[t] != std::numeric_limits<uint16_t>::max() && isfinite(top_d[t]);
    if (valid) {
      int64_t output = static_cast<int64_t>(records[u].id) * graph_degree + scaffold_offset +
                       static_cast<int>(records[u].occurrence) * leaf_degree + selected;
      graph[output] = records[top_v[t]].id;
      ++selected;
    }
  }
}

__global__ void initialize_origins_kernel(uint32_t* origins,
                                          int64_t start,
                                          int64_t rows,
                                          uint32_t origin)
{
  int64_t local_row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (local_row < rows) { origins[start + local_row] = origin; }
}

__global__ void copy_partition_graph_kernel(uint32_t const* source,
                                            int64_t source_rows,
                                            int64_t source_degree,
                                            uint32_t* destination,
                                            int64_t destination_degree,
                                            int64_t base_degree,
                                            uint32_t offset)
{
  constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
  int lane                      = threadIdx.x % 32;
  int warp                      = threadIdx.x / 32;
  int64_t row                   = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= source_rows) { return; }
  int64_t source_base      = row * source_degree;
  int64_t global_row       = row + offset;
  int64_t destination_base = global_row * destination_degree;

  for (int64_t j = lane; j < base_degree; j += 32) {
    destination[destination_base + j] = source[source_base + (j % source_degree)] + offset;
  }
}

__global__ void deduplicate_graph_prefix_kernel(uint32_t const* input,
                                                int64_t rows,
                                                int64_t input_degree,
                                                uint32_t* output,
                                                int64_t output_degree)
{
  constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
  int lane                      = threadIdx.x % 32;
  int warp                      = threadIdx.x / 32;
  int64_t row                   = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK + warp;
  if (row >= rows) { return; }

  int64_t input_base  = row * input_degree;
  int64_t output_base = row * output_degree;
  int selected        = 0;
  for (int64_t tile = 0; tile < input_degree && selected < output_degree; tile += 32) {
    int64_t column     = tile + lane;
    bool first         = column < input_degree;
    uint32_t candidate = first ? input[input_base + column] : uint32_t{0};
    first              = first && candidate < rows && candidate != static_cast<uint32_t>(row);
    for (int64_t prior = 0; prior < column && first; ++prior) {
      if (input[input_base + prior] == candidate) { first = false; }
    }

    unsigned first_mask = __ballot_sync(0xffffffffu, first);
    unsigned lower_mask = lane == 0 ? 0u : (0xffffffffu >> (32 - lane));
    int output_column   = selected + __popc(first_mask & lower_mask);
    if (first && output_column < output_degree) { output[output_base + output_column] = candidate; }
    selected += __popc(first_mask);
  }

  if (selected == 0) {
    if (lane == 0) { output[output_base] = static_cast<uint32_t>((row + 1) % rows); }
    selected = 1;
  }
  if (selected > output_degree) { selected = static_cast<int>(output_degree); }
  for (int64_t column = selected + lane; column < output_degree; column += 32) {
    output[output_base + column] = output[output_base + (column % selected)];
  }
}

}  // namespace
namespace {

template <typename T>
__global__ void manyway_gather_tile_points_kernel(T const* dataset,
                                                  int64_t dim,
                                                  int64_t row_stride,
                                                  partition_membership const* memberships,
                                                  assignment_tile const* tiles,
                                                  int batch_size,
                                                  int tile_rows,
                                                  float* output)
{
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t total  = static_cast<int64_t>(batch_size) * tile_rows * dim;
  for (; linear < total; linear += stride) {
    int64_t d   = linear % dim;
    int64_t row = (linear / dim) % tile_rows;
    int batch   = static_cast<int>(linear / (dim * tile_rows));
    auto tile   = tiles[batch];
    float value = 0.0f;
    if (row < tile.rows) {
      uint32_t id = memberships[tile.input_start + row].id;
      value       = static_cast<float>(dataset[static_cast<int64_t>(id) * row_stride + d]);
    }
    output[linear] = value;
  }
}

template <typename T>
__global__ void manyway_gather_tile_leaders_kernel(T const* dataset,
                                                   int64_t dim,
                                                   int64_t row_stride,
                                                   partition_membership const* memberships,
                                                   assignment_tile const* tiles,
                                                   int batch_size,
                                                   int padded_leaders,
                                                   float* output,
                                                   uint32_t* leader_ids)
{
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t total  = static_cast<int64_t>(batch_size) * padded_leaders * dim;
  for (; linear < total; linear += stride) {
    int64_t d   = linear % dim;
    int leader  = static_cast<int>((linear / dim) % padded_leaders);
    int batch   = static_cast<int>(linear / (dim * padded_leaders));
    auto tile   = tiles[batch];
    float value = 0.0f;
    if (leader < tile.leader_count) {
      int64_t relative = (tile.leader_offset +
                          (static_cast<int64_t>(leader) * tile.group_size) / tile.leader_count) %
                         tile.group_size;
      uint32_t id = memberships[tile.group_start + relative].id;
      value       = static_cast<float>(dataset[static_cast<int64_t>(id) * row_stride + d]);
      if (d == 0) { leader_ids[static_cast<int64_t>(batch) * padded_leaders + leader] = id; }
    }
    output[linear] = value;
  }
}

template <typename T, typename OutT>
__global__ void manyway_gather_leaf_vectors_kernel(T const* dataset,
                                                   int64_t input_dim,
                                                   int64_t row_stride,
                                                   int64_t output_dim,
                                                   int leaf_size,
                                                   partition_membership const* memberships,
                                                   uint32_t const* leaf_starts,
                                                   uint32_t const* leaf_counts,
                                                   uint32_t const* leaf_strides,
                                                   int64_t leaf_offset,
                                                   int64_t leaf_count,
                                                   OutT* leaf_vectors)
{
  int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  int64_t total  = leaf_count * leaf_size * output_dim;
  for (; linear < total; linear += stride) {
    int64_t d          = linear % output_dim;
    int64_t local_row  = (linear / output_dim) % leaf_size;
    int64_t local_leaf = linear / (output_dim * leaf_size);
    int64_t leaf       = leaf_offset + local_leaf;
    int64_t leaf_n     = static_cast<int64_t>(leaf_counts[leaf]);
    OutT value         = 0;
    if (local_row < leaf_n && d < input_dim) {
      uint32_t point =
        memberships[leaf_starts[leaf] + local_row * static_cast<int64_t>(leaf_strides[leaf])].id;
      auto input = dataset[static_cast<int64_t>(point) * row_stride + d];
      value      = static_cast<OutT>(input);
    }
    leaf_vectors[linear] = value;
  }
}

template <typename T>
__global__ void manyway_l2_norms_kernel(
  T const* dataset, int64_t rows, int64_t dim, int64_t row_stride, float* norms)
{
  using WarpReduce = cub::WarpReduce<float>;
  __shared__ typename WarpReduce::TempStorage temp_storage[ROW_WARPS_PER_BLOCK];

  int lane    = threadIdx.x % 32;
  int warp    = threadIdx.x / 32;
  int64_t row = static_cast<int64_t>(blockIdx.x) * ROW_WARPS_PER_BLOCK + warp;
  if (row >= rows) { return; }

  float sum      = 0.0f;
  T const* point = dataset + row * row_stride;
  for (int64_t d = lane; d < dim; d += 32) {
    float value = static_cast<float>(point[d]);
    sum         = fmaf(value, value, sum);
  }
  sum = WarpReduce(temp_storage[warp]).Sum(sum);
  if (lane == 0) { norms[row] = sum; }
}

}  // namespace

void launch_initialize_root_memberships(cudaStream_t stream,
                                        partition_membership* memberships,
                                        int64_t rows)
{
  auto blocks = static_cast<int>(ceil_div(rows, THREADS_PER_BLOCK));
  initialize_root_memberships_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(memberships, rows);
}

void launch_carry_completed_parents(cudaStream_t stream,
                                    partition_membership const* input,
                                    carry_span const* spans,
                                    int span_count,
                                    partition_membership* output,
                                    uint32_t* output_keys)
{
  carry_completed_parents_kernel<<<span_count, THREADS_PER_BLOCK, 0, stream>>>(
    input, spans, output, output_keys);
}

void launch_materialize_tile_distances(cudaStream_t stream,
                                       float* dots,
                                       int batch_size,
                                       int tile_rows,
                                       int padded_leaders,
                                       float const* norms,
                                       uint32_t const* leader_ids,
                                       partition_membership const* input_memberships,
                                       assignment_tile const* tiles)
{
  auto blocks = strided_grid_size(static_cast<int64_t>(batch_size) * tile_rows * padded_leaders);
  materialize_tile_distances_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
    dots, batch_size, tile_rows, padded_leaders, norms, leader_ids, input_memberships, tiles);
}

void launch_emit_tile_assignments(cudaStream_t stream,
                                  int const* selected_leaders,
                                  int batch_size,
                                  int tile_rows,
                                  int fanout,
                                  int occurrence_stride,
                                  partition_membership const* input_memberships,
                                  assignment_tile const* tiles,
                                  uint32_t* output_keys,
                                  partition_membership* output_memberships)
{
  auto blocks = strided_grid_size(static_cast<int64_t>(batch_size) * tile_rows);
  emit_tile_assignments_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(selected_leaders,
                                                                         batch_size,
                                                                         tile_rows,
                                                                         fanout,
                                                                         occurrence_stride,
                                                                         input_memberships,
                                                                         tiles,
                                                                         output_keys,
                                                                         output_memberships);
}

void launch_initialize_self_scaffold(cudaStream_t stream,
                                     uint32_t* graph,
                                     int64_t rows,
                                     int64_t graph_degree,
                                     int64_t scaffold_offset,
                                     int64_t scaffold_degree)
{
  auto blocks = strided_grid_size(rows * scaffold_degree);
  initialize_self_scaffold_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
    graph, rows, graph_degree, scaffold_offset, scaffold_degree);
}

void launch_leaf_gram_knn(cudaStream_t stream,
                          float const* gram,
                          partition_membership const* memberships,
                          uint32_t const* origins,
                          uint32_t const* leaf_starts,
                          uint32_t const* leaf_counts,
                          uint32_t const* leaf_strides,
                          int64_t leaf_offset,
                          int64_t leaf_count,
                          int leaf_size,
                          int leaf_degree,
                          int64_t graph_degree,
                          int64_t scaffold_offset,
                          uint32_t* graph)
{
  leaf_gram_knn_kernel<<<static_cast<int>(leaf_count), leaf_size, 0, stream>>>(gram,
                                                                               memberships,
                                                                               origins,
                                                                               leaf_starts,
                                                                               leaf_counts,
                                                                               leaf_strides,
                                                                               leaf_offset,
                                                                               leaf_count,
                                                                               leaf_size,
                                                                               leaf_degree,
                                                                               graph_degree,
                                                                               scaffold_offset,
                                                                               graph);
}

void launch_initialize_origins(
  cudaStream_t stream, uint32_t* origins, int64_t start, int64_t rows, uint32_t origin)
{
  auto blocks = static_cast<int>(ceil_div(rows, THREADS_PER_BLOCK));
  initialize_origins_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(origins, start, rows, origin);
}

void launch_copy_partition_graph(cudaStream_t stream,
                                 uint32_t const* source,
                                 int64_t source_rows,
                                 int64_t source_degree,
                                 uint32_t* destination,
                                 int64_t destination_degree,
                                 int64_t base_degree,
                                 uint32_t offset)
{
  constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
  auto blocks                   = static_cast<int>(ceil_div(source_rows, WARPS_PER_BLOCK));
  copy_partition_graph_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
    source, source_rows, source_degree, destination, destination_degree, base_degree, offset);
}

void launch_deduplicate_graph_prefix(cudaStream_t stream,
                                     uint32_t const* input,
                                     int64_t rows,
                                     int64_t input_degree,
                                     uint32_t* output,
                                     int64_t output_degree)
{
  constexpr int WARPS_PER_BLOCK = THREADS_PER_BLOCK / 32;
  auto blocks                   = static_cast<int>(ceil_div(rows, WARPS_PER_BLOCK));
  deduplicate_graph_prefix_kernel<<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
    input, rows, input_degree, output, output_degree);
}

template <typename T>
void launch_manyway_gather_tile_points(cudaStream_t stream,
                                       T const* dataset,
                                       int64_t dim,
                                       int64_t row_stride,
                                       partition_membership const* memberships,
                                       assignment_tile const* tiles,
                                       int batch_size,
                                       int tile_rows,
                                       float* output)
{
  int blocks = strided_grid_size(static_cast<int64_t>(batch_size) * tile_rows * dim);
  manyway_gather_tile_points_kernel<T><<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
    dataset, dim, row_stride, memberships, tiles, batch_size, tile_rows, output);
}

template <typename T>
void launch_manyway_gather_tile_leaders(cudaStream_t stream,
                                        T const* dataset,
                                        int64_t dim,
                                        int64_t row_stride,
                                        partition_membership const* memberships,
                                        assignment_tile const* tiles,
                                        int batch_size,
                                        int padded_leaders,
                                        float* output,
                                        uint32_t* leader_ids)
{
  int blocks = strided_grid_size(static_cast<int64_t>(batch_size) * padded_leaders * dim);
  manyway_gather_tile_leaders_kernel<T><<<blocks, THREADS_PER_BLOCK, 0, stream>>>(
    dataset, dim, row_stride, memberships, tiles, batch_size, padded_leaders, output, leader_ids);
}

template <typename T>
void launch_manyway_gather_leaf_vectors(cudaStream_t stream,
                                        T const* dataset,
                                        int64_t input_dim,
                                        int64_t row_stride,
                                        int64_t output_dim,
                                        int leaf_size,
                                        partition_membership const* memberships,
                                        uint32_t const* leaf_starts,
                                        uint32_t const* leaf_counts,
                                        uint32_t const* leaf_strides,
                                        int64_t leaf_offset,
                                        int64_t leaf_count,
                                        float* leaf_vectors)
{
  int blocks = strided_grid_size(leaf_count * leaf_size * output_dim);
  manyway_gather_leaf_vectors_kernel<T, float>
    <<<blocks, THREADS_PER_BLOCK, 0, stream>>>(dataset,
                                               input_dim,
                                               row_stride,
                                               output_dim,
                                               leaf_size,
                                               memberships,
                                               leaf_starts,
                                               leaf_counts,
                                               leaf_strides,
                                               leaf_offset,
                                               leaf_count,
                                               leaf_vectors);
}

template <typename T>
void launch_manyway_l2_norms(cudaStream_t stream,
                             T const* dataset,
                             int64_t rows,
                             int64_t dim,
                             int64_t row_stride,
                             float* norms)
{
  int blocks = static_cast<int>((rows + ROW_WARPS_PER_BLOCK - 1) / ROW_WARPS_PER_BLOCK);
  manyway_l2_norms_kernel<T>
    <<<blocks, ROW_WARPS_PER_BLOCK * 32, 0, stream>>>(dataset, rows, dim, row_stride, norms);
}

#define CUVS_INST_MANYWAY_DATA(T)                                                  \
  template void launch_manyway_gather_tile_points<T>(cudaStream_t,                 \
                                                     T const*,                     \
                                                     int64_t,                      \
                                                     int64_t,                      \
                                                     partition_membership const*,  \
                                                     assignment_tile const*,       \
                                                     int,                          \
                                                     int,                          \
                                                     float*);                      \
  template void launch_manyway_gather_tile_leaders<T>(cudaStream_t,                \
                                                      T const*,                    \
                                                      int64_t,                     \
                                                      int64_t,                     \
                                                      partition_membership const*, \
                                                      assignment_tile const*,      \
                                                      int,                         \
                                                      int,                         \
                                                      float*,                      \
                                                      uint32_t*);                  \
  template void launch_manyway_gather_leaf_vectors<T>(cudaStream_t,                \
                                                      T const*,                    \
                                                      int64_t,                     \
                                                      int64_t,                     \
                                                      int64_t,                     \
                                                      int,                         \
                                                      partition_membership const*, \
                                                      uint32_t const*,             \
                                                      uint32_t const*,             \
                                                      uint32_t const*,             \
                                                      int64_t,                     \
                                                      int64_t,                     \
                                                      float*);                     \
  template void launch_manyway_l2_norms<T>(                                        \
    cudaStream_t, T const*, int64_t, int64_t, int64_t, float*);

CUVS_INST_MANYWAY_DATA(float);
CUVS_INST_MANYWAY_DATA(half);
CUVS_INST_MANYWAY_DATA(int8_t);
CUVS_INST_MANYWAY_DATA(uint8_t);

#undef CUVS_INST_MANYWAY_DATA

}  // namespace cuvs::neighbors::cagra::detail::merge_scaffold
