// The cuTile backend of the batched top-1 nearest center (predict_batched): the nearest center of every row
// of every subspace, with the fused kernel of fused_1nn_batched_kernel.py. The kernels are built into the
// library from fused_1nn_batched_cutile_matrix.json. plan_cutile_predict chooses one for a problem, and
// predict_batched (kmeans_balanced_batched.cuh) uses it, or top_1_nn_unfused_batched when there is none.
#pragma once

#include "../cluster/detail/kmeans_common.cuh"
#include "fused_1nn_batched_cutile_tags.hpp"  // generated from the JSON matrix, see CMakeLists.txt

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cuvs/detail/jit_lto/TileAlgorithmPlanner.hpp>
#include <cuvs/detail/jit_lto/cutile_module.hpp>

#include <cuda/memory_resource>
#include <cuda_runtime.h>
#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace cuvs::neighbors::ivf_pq::detail {

// The cuTile backend: the nearest center with a fused kernel (fused_1nn_batched_kernel.py). Plays the
// role of top_1_nn_unfused_batched: the same arguments, the same result, but one fused kernel instead of
// a GEMM and a reduction, so no table of dot products is written to memory.
// The kernels are cubins that the build makes from the JSON matrix (fused_1nn_batched_cutile_matrix.json,
// see CMakeLists.txt) and embeds in the library, as it does for the fused_1nn kernels. plan_cutile_predict
// (below) chooses one for a problem, and the launcher of the library (TileAlgorithmPlanner) loads it.

// What the library gives us to run a kernel: call launcher->dispatch(...) on it.
using kernel_launcher = std::shared_ptr<rtcx::algorithm_launcher>;

// Gets the launcher of one embedded kernel. The tag names the kernel (the tags are generated from the JSON
// matrix, see CMakeLists.txt). The first call loads the kernel onto the GPU, the next calls reuse it.
template <typename Tag>
inline kernel_launcher pq_predict_launcher()
{
  // The kernels loaded so far, kept for the whole program.
  static cuvs::detail::jit_lto::TileLauncherCache loaded_kernels{};

  // The library's loader. "pq_predict_batched" is the name of the kernel inside every one of our cubins
  // (set in export_fused_1nn_batched.py).
  cuvs::detail::jit_lto::TileAlgorithmPlanner loader("pq_predict_batched", loaded_kernels);

  // Tell it which cubin: the one built into the library under this tag.
  loader.add_static_fragment<Tag>();

  // Load it (or take it from loaded_kernels). nullptr if this GPU has no matching cubin.
  return loader.try_get_launcher();
}

// ---------------------------------------------------------------------------------------------
// The planner: which cuTile kernel (if any) to use for a given problem. It only decides; it does not
// load or launch anything. The kernels it names are the rows of the JSON matrix.
// ---------------------------------------------------------------------------------------------

// The kernel without the loop over k (one tile holds the whole pq_len) or the one with the loop.
enum class cutile_predict_variant { loop, no_loop_k };

// How the arrays are promised to be laid out (see array_constraint in export_fused_1nn_batched.py):
// relaxed = no promise about row strides (any pq_len); strict = row strides are multiples of 4
// elements (only when pq_len % 4 == 0).
enum class cutile_predict_layout { relaxed, strict };

struct cutile_predict_plan {
  bool use_cutile = false;  // false: cuTile cannot be used here, use the unfused path instead
  cutile_predict_variant variant = cutile_predict_variant::loop;
  cutile_predict_layout layout   = cutile_predict_layout::relaxed;
  int tile_m                     = 0;
  int tile_n                     = 0;
  int tile_k                     = 0;
  int occupancy                  = 0;  // 0 = no occupancy hint
  kernel_launcher (*launcher)()  = nullptr;  // gets the embedded kernel of the chosen row, see pq_predict_launcher
};

// One row of the JSON matrix (fused_1nn_batched_cutile_matrix.json) after CMake has multiplied its lists:
// the kernel to use for one GPU, one pq_len and one n_clusters.
struct cutile_predict_kernel_config {
  cutile_predict_variant variant;
  cutile_predict_layout layout;
  int tile_m;
  int tile_n;
  int tile_k;
  int occupancy;  // 0 = no occupancy hint
  int pq_len;
  int n_clusters;
  int cc_major;
  int cc_minor;
  kernel_launcher (*launcher)();  // pq_predict_launcher<the tag of this kernel>
};

// The entries of the JSON matrix (fused_1nn_batched_cutile_matrix.json): the rows are generated from it by
// CMake (generate_string_matrix, in CMakeLists.txt). One kernel per GPU, pq_len and n_clusters (the rule
// that chooses a row is in plan_cutile_predict).
// The table has strict rows only, from pq_len 8: train_per_subset pads every pq_len to a multiple of 8
// (padding beat the relaxed kernels, see train_per_subset_padded_len). Relaxed rows can still be added to
// the JSON for a caller with unpadded rows; without one such a problem falls back to the unfused path.
// The kernels have no mask for a partial tile of centers, so every row needs tile_n | n_clusters (checked
// below). The JSON has one entry per pq_len; its tile_n is given per n_clusters, as min(swept tile_n,
// n_clusters) (n_clusters is a power of two, so that always divides it).
// TODO(sweep): the tiles were swept with n_clusters 256 only (bench/tn_divides_study, 2026-12-22); the
// other n_clusters reuse them with the capped tile_n. Every n_clusters, and every other GPU (only sm_90,
// H100, now), needs its own sweep.
inline constexpr cutile_predict_kernel_config kCutilePredictKernelConfigs[] = {
#include "fused_1nn_batched_cutile_kernel_configs.inc"
};

// The rules the rows have to follow, checked when the code is compiled (a wrong row fails the build):
//   - no two rows for the same GPU, pq_len, n_clusters and layout;
//   - strict only when pq_len and n_clusters are multiples of 4 (the strides promised multiples of 4
//     elements: dim and n * dim for points and centers, n_clusters for the norms);
//   - no loop over k only when tile_k >= pq_len (one tile has to hold the whole pq_len, otherwise the
//     columns after tile_k are silently ignored: wrong results);
//   - tile_n divides n_clusters: the kernels do not mask a partial last tile of centers (its zero-padded
//     centers would score 0 and could win, giving labels >= n_clusters), see fused_1nn_batched_kernel.py;
constexpr bool cutile_predict_kernel_configs_valid(std::span<const cutile_predict_kernel_config> kernel_table)
{
  for (const auto& row : kernel_table) {
    if (row.tile_n <= 0 || row.n_clusters % row.tile_n != 0) { return false; }
    if (row.layout == cutile_predict_layout::strict && (row.pq_len % 4 != 0 || row.n_clusters % 4 != 0)) {
      return false;
    }
    if (row.variant == cutile_predict_variant::no_loop_k && row.tile_k < row.pq_len) { return false; }
    int same = 0;
    for (const auto& other_row : kernel_table) {
      same += row.cc_major == other_row.cc_major && row.cc_minor == other_row.cc_minor &&
              row.n_clusters == other_row.n_clusters && row.pq_len == other_row.pq_len &&
              row.layout == other_row.layout;
    }
    if (same != 1) { return false; }
  }
  return true;
}
static_assert(cutile_predict_kernel_configs_valid(kCutilePredictKernelConfigs),
              "fused_1nn_batched_cutile_matrix.json has a row that breaks a rule, see "
              "cutile_predict_kernel_configs_valid");

// Chooses the kernel for a problem from the entries (the JSON matrix). The row is the one of this GPU and
// n_clusters with the smallest pq_len that is at least the problem's pq_len, and above the last row the
// last row, if it is a loop row. A strict row is used only when pq_len and n_clusters are multiples of 4,
// and wins over a relaxed row of the same pq_len. No row can serve the problem (another GPU or n_clusters,
// or a pq_len that is not a multiple of 4 and above the relaxed rows): use_cutile = false, the caller
// uses the unfused path.
inline cutile_predict_plan plan_cutile_predict(int64_t pq_len,
                                               int64_t n_clusters,
                                               int cc_major,
                                               int cc_minor,
                                               std::span<const cutile_predict_kernel_config> kernel_table)
{
  cutile_predict_plan plan;  // use_cutile = false: the default is the unfused path
  const bool strict_ok = pq_len % 4 == 0 && n_clusters % 4 == 0;

  // The rows this problem can use: this GPU and n_clusters, and strict rows only if strict is allowed.
  auto usable = [&](const cutile_predict_kernel_config& row) {
    return row.cc_major == cc_major && row.cc_minor == cc_minor && row.n_clusters == n_clusters &&
           (row.layout == cutile_predict_layout::relaxed || strict_ok);
  };
  auto is_strict = [](const cutile_predict_kernel_config& row) {
    return row.layout == cutile_predict_layout::strict;
  };

  // One pass over the usable rows, keeping two of them (strict wins a tie on pq_len):
  //   covering: the smallest pq_len that is at least the problem's;
  //   last:     the largest pq_len, for a pq_len above every row.
  const cutile_predict_kernel_config* covering = nullptr;
  const cutile_predict_kernel_config* last     = nullptr;
  for (const auto& row : kernel_table) {
    if (!usable(row)) { continue; }
    // Take this row as covering if it can hold the problem's pq_len (row.pq_len >= pq_len) and it is a
    // better fit than the current one: none chosen yet, or a smaller pq_len, or the same pq_len and strict.
    if (row.pq_len >= pq_len &&
        (covering == nullptr || row.pq_len < covering->pq_len ||
         (row.pq_len == covering->pq_len && is_strict(row)))) {
      covering = &row;
    }
    // Take this row as last if none is chosen yet, or it has a larger pq_len, or the same pq_len and strict.
    if (last == nullptr || row.pq_len > last->pq_len ||
        (row.pq_len == last->pq_len && is_strict(row))) {
      last = &row;
    }
  }

  const cutile_predict_kernel_config* chosen_row = covering != nullptr ? covering : last;
  if (chosen_row == nullptr) { return plan; }
  // Above every row only a loop row can serve the pq_len (a no-loop row would ignore the columns after tile_k).
  if (covering == nullptr && chosen_row->variant == cutile_predict_variant::no_loop_k) { return plan; }

  plan.use_cutile = true;
  plan.variant    = chosen_row->variant;
  plan.layout     = chosen_row->layout;
  plan.tile_m     = chosen_row->tile_m;
  plan.tile_n     = chosen_row->tile_n;
  plan.tile_k     = chosen_row->tile_k;
  plan.occupancy  = chosen_row->occupancy;
  plan.launcher   = chosen_row->launcher;
  return plan;
}

// The nearest center of every row of every subspace, same arguments as top_1_nn_unfused_batched:
//   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
// The plan (plan_cutile_predict) names the kernel to run; it must have use_cutile set.
inline void top_1_nn_cutile_batched(const raft::resources& handle,
                                    const cutile_predict_plan& plan,
                                    int64_t n_batches,
                                    const float* centers,
                                    int64_t n_clusters,
                                    int64_t dim,
                                    const float* dataset,
                                    int64_t n_rows,
                                    uint32_t* labels,
                                    std::optional<cuda::mr::device_resource_ref> mr = std::nullopt)
{
  if (n_batches == 0 || n_rows == 0) { return; }

  // The export (export_fused_1nn_batched.py, array_constraint) promises the compiler that the base address of
  // every array is divisible by 16 bytes. A false promise gives wrong results without an error, so check it.
  // The centers of a chunk of subspaces start at (first subspace) * n_clusters * dim elements into the
  // codebook (train_per_subset), so they are aligned when n_clusters is a multiple of 4: pq_bits is
  // within [4, 8] (index_impl::check_consistency), so n_clusters is 16 ... 256.
  RAFT_EXPECTS(n_clusters % 4 == 0,
               "top_1_nn_cutile_batched: n_clusters must be a multiple of 4 (got %ld), so that the "
               "centers of every chunk of subspaces start at a 16-byte aligned address",
               static_cast<long>(n_clusters));
  auto aligned16 = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
  RAFT_EXPECTS(aligned16(dataset) && aligned16(centers) && aligned16(labels),
               "top_1_nn_cutile_batched: the dataset, centers and labels must be 16-byte aligned "
               "(the cubin was exported with base_addr_divisible_by=16)");

  auto stream  = raft::resource::get_cuda_stream(handle);
  auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));
  RAFT_EXPECTS(plan.use_cutile, "top_1_nn_cutile_batched: the plan does not use cuTile");
  // The kernels have no mask for a partial last tile of centers (fused_1nn_batched_kernel.py): a tile_n that
  // does not divide n_clusters gives wrong labels without an error.
  RAFT_EXPECTS(plan.tile_n > 0 && n_clusters % plan.tile_n == 0,
               "top_1_nn_cutile_batched: tile_n (%d) must divide n_clusters (%ld)",
               plan.tile_n,
               static_cast<long>(n_clusters));
  const int tile_m = plan.tile_m;
  auto launcher    = plan.launcher();
  RAFT_EXPECTS(launcher != nullptr,
               "top_1_nn_cutile_batched: the kernel of the plan is not in the library");

  // The squared norms of the centers, rounded to TF32 as the library does for its cuTile search
  // (compute_tf32_norms in minClusterDistanceCompute.cu, plan.norm_policy == Tf32): every element is
  // rounded to TF32 before it is squared. Plain float32 norms made the k-means loop run 5-10 iterations
  // longer than the library's (on deep, sift, wiki and openai).
  rmm::device_uvector<float> center_norms(size_t(n_batches) * size_t(n_clusters), stream, mem_res);
  cuvs::cluster::kmeans::detail::compute_tf32_norms<int64_t>(
    handle, centers, center_norms.data(), n_batches * n_clusters, dim, false);

  // The arguments, in the order of the kernel's signature (export_fused_1nn_batched.py). The cuTile calling
  // convention passes every array as: pointer, then its shape, then its strides (in elements). The
  // shapes, the strides and n_centers are int32, as declared in the export. The three tile sizes are
  // compile-time constants and are not passed.
  using kernel_t = void(const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,  // points
                        const void*, int32_t, int32_t, int32_t, int32_t, int32_t, int32_t,  // centers
                        const void*, int32_t, int32_t, int32_t, int32_t,                    // center norms
                        void*, int32_t, int32_t, int32_t, int32_t,                          // labels
                        int32_t);                                                           // n_centers

  int32_t n_r = static_cast<int32_t>(n_rows);
  int32_t n_c = static_cast<int32_t>(n_clusters);
  int32_t d   = static_cast<int32_t>(dim);

  // Points [n_b, n_r, d]: strides {n_r * d, d, 1}.
  int32_t points_stride0 = n_r * d, points_stride1 = d, one = 1;
  // Centers [n_b, n_c, d]: strides {n_c * d, d, 1}.
  int32_t centers_stride0 = n_c * d, centers_stride1 = d;
  // Center norms [n_b, n_c]: strides {n_c, 1}.
  int32_t norms_stride0 = n_c;
  // Labels [n_b, n_r]: strides {n_r, 1}.
  int32_t labels_stride0 = n_r;

  // The grid has one block row per subspace, at most 65535, so more subspaces run in chunks. A chunk is a
  // multiple of 4 subspaces, so that every array of the next chunk starts at a 16-byte aligned address.
  constexpr int64_t max_subspaces_per_launch = 65532;
  for (int64_t first = 0; first < n_batches; first += max_subspaces_per_launch) {
    const int64_t n_sub = std::min(max_subspaces_per_launch, n_batches - first);
    // The kernel only reads the points, the centers and the norms (read_only in the export): const void*.
    const void* points_ptr  = dataset + first * n_rows * dim;
    const void* centers_ptr = centers + first * n_clusters * dim;
    const void* norms_ptr   = center_norms.data() + first * n_clusters;
    void* labels_ptr        = labels + first * n_rows;  // uint32 labels are read as int32: the same bits
    int32_t n_b             = static_cast<int32_t>(n_sub);

    // One block per tile of tile_m points and per subspace. The block size (1, 1, 1) is what the
    // library passes for its cuTile kernels: the compiler decides the number of threads.
    dim3 grid(static_cast<unsigned int>((n_rows + tile_m - 1) / tile_m),
              static_cast<unsigned int>(n_sub),
              1);
    dim3 block(1, 1, 1);
    launcher->template dispatch<kernel_t>(stream.get(),
                                          grid,
                                          block,
                                          0,
                                          points_ptr, n_b, n_r, d, points_stride0, points_stride1, one,
                                          centers_ptr, n_b, n_c, d, centers_stride0, centers_stride1, one,
                                          norms_ptr, n_b, n_c, norms_stride0, one,
                                          labels_ptr, n_b, n_r, labels_stride0, one,
                                          n_c);
  }
}

}  // namespace cuvs::neighbors::ivf_pq::detail
