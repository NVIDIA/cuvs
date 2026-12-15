// Experiment harness, the nearest center of every row of every subspace (top_1_nn, batched), with its
// two backends: unfused (a GEMM and reduce_min_batched_kernel) and cuTile (the fused kernel of
// pq_exp_fused_predict.py, loaded from a cubin). Not part of the library. Included by
// pq_exp_predict.cuh, which chooses the backend.
#pragma once

#include "ivf_pq_build.cuh"

#include <raft/core/resource/cublas_handle.hpp>
#include <raft/linalg/detail/cublas_wrappers.hpp>
#include <raft/linalg/coalesced_reduction.cuh>
#include <raft/linalg/norm.cuh>
#include <mma.h>

#include <cub/block/block_reduce.cuh>

#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <optional>
#include <vector>

namespace cuvs::neighbors::ivf_pq::detail {

// The library's tf32_square_op (minClusterDistanceCompute.cu:41): round to TF32, then square.
struct pq_exp_tf32_square_op {
  template <typename IndexT>
  __device__ float operator()(float value, IndexT) const
  {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    value = nvcuda::wmma::__float_to_tf32(value);
#endif
    return value * value;
  }
};

// Combines two candidates: the smaller value wins, and on a tie the lower key (the library's
// Reducer, unfused_distance_nn.cuh:40-54, with float and int fixed).
struct min_pair_reducer {
  using pair_t = raft::KeyValuePair<int, float>;
  __device__ pair_t operator()(const pair_t& a, const pair_t& b) const
  {
    return (a.value < b.value || (a.value == b.value && a.key < b.key)) ? a : b;
  }
};

// Batched reduce_min_kernel (unfused_distance_nn.cuh:56-117): one block per (problem, row), the
// threads share the columns of that row of the table, and cub::BlockReduce picks the best. The score
// is ||c||^2 - 2 x.c: the norm of the point is the same for every center, so it is left out (and so
// is the clamp at zero). The output is the label.
template <int TPB>
__global__ void reduce_min_batched_kernel(uint32_t* labels,
                                          const float* dot_products,
                                          const float* center_norms,
                                          int64_t n_rows,
                                          int64_t n_clusters)
{
  const int64_t batch = blockIdx.y;  // which problem (subspace)
  const int64_t row   = blockIdx.x;  // which point of that problem
  const float* row_dot_products   = dot_products + (batch * n_rows + row) * n_clusters;
  const float* batch_center_norms = center_norms + batch * n_clusters;

  min_pair_reducer::pair_t thread_best;
  thread_best.value = FLT_MAX;  // nothing found yet
  thread_best.key   = INT_MAX;

  // Unrolled so the loads of the next centers are issued before the first score is computed
  // (the profile shows the warps waiting on the loads at the score line).
#pragma unroll 4
  for (int center = threadIdx.x; center < n_clusters; center += TPB) {
    // One fused multiply-add: ||c||^2 - 2 x.c (the profile showed a separate multiply and subtract).
    const float score = fmaf(-2.0f, row_dot_products[center], batch_center_norms[center]);
    if (score < thread_best.value) {
      thread_best.value = score;
      thread_best.key   = center;
    }
  }

  using block_reduce_t = cub::BlockReduce<min_pair_reducer::pair_t, TPB>;
  __shared__ typename block_reduce_t::TempStorage temp_storage;
  // every thread of the block calls Reduce; the result is only valid in thread 0
  const auto block_best = block_reduce_t(temp_storage).Reduce(thread_best, min_pair_reducer{});

  if (threadIdx.x == 0) { labels[batch * n_rows + row] = static_cast<uint32_t>(block_best.key); }
}

// Batched top_1_nn_unfused (fused_distance_nn-inl.cuh:537): the nearest center of every row of
// `n_batches` problems, in three steps: the norms of the centers, the dot products (one strided
// batched gemm) and the reduction kernel. Every array has a leading batch dimension:
//   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
// The table of dot products is the only buffer that grows into the gigabytes with n_batches
// (4 B * n_rows * n_clusters per problem), so it holds a GROUP of problems at a time and the
// function loops over the groups. The group size is the number of problems whose table fits in
// 80% of the free workspace (the library's calc_minibatch_size uses the same fraction).
inline void top_1_nn_unfused_batched(const raft::resources& handle,
                                     int64_t n_batches,
                                     const float* centers,
                                     int64_t n_clusters,
                                     int64_t dim,
                                     const float* dataset,
                                     int64_t n_rows,
                                     uint32_t* labels,
                                     std::optional<rmm::device_async_resource_ref> mr = std::nullopt)
{
  auto stream  = raft::resource::get_cuda_stream(handle);
  auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));

  // The squared norms of the centers of all the problems, once. The centers are contiguous, so one
  // call over [n_batches * n_clusters, dim] covers all of them.
  rmm::device_uvector<float> center_norms(size_t(n_batches) * size_t(n_clusters), stream, mem_res);
  raft::linalg::norm<raft::linalg::L2Norm, raft::Apply::ALONG_ROWS>(
    handle,
    raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
      centers, n_batches * n_clusters, dim),
    raft::make_device_vector_view<float, int64_t>(center_norms.data(), n_batches * n_clusters),
    raft::identity_op{});

  // The group size. At least one problem; at most 65535 (the y dimension of the grid).
  const size_t table_bytes_per_batch = size_t(n_rows) * size_t(n_clusters) * sizeof(float);
  const size_t budget_bytes            = raft::resource::get_workspace_free_bytes(handle) / 10 * 8;
  int64_t group_size                   = std::max<int64_t>(1, budget_bytes / table_bytes_per_batch);
  group_size                           = std::min<int64_t>({group_size, n_batches, 65535});

  // The table of dot products for one group, reused by every group.
  rmm::device_uvector<float> dot_products(size_t(group_size) * size_t(n_rows) * size_t(n_clusters),
                                          stream,
                                          mem_res);

  for (int64_t first = 0; first < n_batches; first += group_size) {
    const int64_t group = std::min(group_size, n_batches - first);

    // dot_products[b] = dataset[first + b] * centers[first + b]^T for the problems of this group.
    // cuBLAS is column-major and our matrices are row-major, so the roles of A and B are swapped
    // (as in pairwise_distance_gemm, unfused_distance_nn.cuh:220). alpha = 1 and beta = 0: the
    // output is overwritten. Plain float32; the library uses TF32 here by default.
    float alpha = 1.0;
    float beta  = 0.0;
    cublasStatus_t status = raft::linalg::detail::cublasgemmStridedBatched<float>(
      raft::resource::get_cublas_handle(handle),
      CUBLAS_OP_T,
      CUBLAS_OP_N,
      int(n_clusters),
      int(n_rows),
      int(dim),
      &alpha,
      centers + first * n_clusters * dim,
      int(dim),
      int64_t(n_clusters) * int64_t(dim),
      dataset + first * n_rows * dim,
      int(dim),
      int64_t(n_rows) * int64_t(dim),
      &beta,
      dot_products.data(),
      int(n_clusters),
      int64_t(n_rows) * int64_t(n_clusters),
      int(group),
      stream.get());
    RAFT_EXPECTS(status == CUBLAS_STATUS_SUCCESS, "strided batched gemm failed");

    // One block per (problem, row): grid.x = the rows, grid.y = the problems of the group.
    // The library's reduce_min uses TPB = 128 (unfused_distance_nn.cuh:157). Base point (192
    // problems, 256 centers, 65536 rows, pq_len 8), with the fma and the unroll: TPB 128 = 13.89 ms,
    // TPB 64 = 12.64 ms (best), TPB 32 = 14.84 ms (the 32 blocks per SM limit caps occupancy at 50%).
    constexpr int TPB = 64;
    dim3 grid(static_cast<unsigned int>(n_rows), static_cast<unsigned int>(group));
    reduce_min_batched_kernel<TPB><<<grid, TPB, 0, stream.get()>>>(labels + first * n_rows,
                                                                   dot_products.data(),
                                                                   center_norms.data() + first * n_clusters,
                                                                   n_rows,
                                                                   n_clusters);
    RAFT_CUDA_TRY(cudaGetLastError());
  }
}

// The cuTile backend: the nearest center with a fused kernel (pq_exp_fused_predict.py), loaded from a
// cubin made by pq_exp_export_predict.py. Plays the role of top_1_nn_unfused_batched: the same
// arguments, the same result, but one fused kernel instead of a GEMM and a reduction, so no table of
// dot products is written to memory. Two environment variables:
//   PQ_EXP_CUBIN=path    the cubin file (required)
//   PQ_EXP_TILE_M=N      the tile_m the cubin was exported with (default 128); it sets the grid size
// How the cubin is loaded and launched is how the library does it for its cuTile kernels
// (try_load_cutile_launcher in cuvs/detail/jit_lto/cutile_module.hpp, rtcx::algorithm_launcher::call),
// without the planner and the JSON.

// The loaded cubin. It is never unloaded (the process ends soon enough for an experiment).
struct cutile_predict_module {
  cudaLibrary_t library = nullptr;
  cudaKernel_t kernel   = nullptr;
  int tile_m            = 128;
};

// Loads the cubin on the first call, then returns the same module.
inline const cutile_predict_module& get_cutile_predict_module()
{
  static const cutile_predict_module module = [] {
    const char* path = std::getenv("PQ_EXP_CUBIN");
    RAFT_EXPECTS(path != nullptr && *path != '\0',
                 "PQ_EXP_CUBIN must be the path of the cubin made by pq_exp_export_predict.py");
    std::ifstream file(path, std::ios::binary);
    RAFT_EXPECTS(file.good(), "cannot open the cubin %s", path);
    std::vector<char> image((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());

    cutile_predict_module m;
    RAFT_CUDA_TRY(cudaLibraryLoadData(&m.library, image.data(), nullptr, nullptr, 0, nullptr, nullptr, 0));
    // The name is the symbol set in pq_exp_export_predict.py (KERNEL_SYMBOL).
    RAFT_CUDA_TRY(cudaLibraryGetKernel(&m.kernel, m.library, "pq_predict_batched"));
    if (const char* tile_m = std::getenv("PQ_EXP_TILE_M")) { m.tile_m = std::atoi(tile_m); }
    return m;
  }();
  return module;
}

// The nearest center of every row of every subspace, same arguments as top_1_nn_unfused_batched:
//   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
inline void top_1_nn_cutile_batched(const raft::resources& handle,
                                    int64_t n_batches,
                                    const float* centers,
                                    int64_t n_clusters,
                                    int64_t dim,
                                    const float* dataset,
                                    int64_t n_rows,
                                    uint32_t* labels,
                                    std::optional<rmm::device_async_resource_ref> mr = std::nullopt)
{
  RAFT_EXPECTS(n_batches <= 65535, "the grid has one block row per subspace, at most 65535");
  if (n_batches == 0 || n_rows == 0) { return; }
  auto stream  = raft::resource::get_cuda_stream(handle);
  auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));
  const auto& module = get_cutile_predict_module();

  // The squared norms of the centers, rounded to TF32 as the library does for its cuTile search
  // (compute_tf32_norms in minClusterDistanceCompute.cu, plan.norm_policy == Tf32): every element is
  // rounded to TF32 before it is squared. Plain float32 norms made the k-means loop run 5-10 iterations
  // longer than the library's (on deep, sift, wiki and openai).
  rmm::device_uvector<float> center_norms(size_t(n_batches) * size_t(n_clusters), stream, mem_res);
  raft::linalg::coalesced_reduction(
    handle,
    raft::make_device_matrix_view<const float, int64_t>(centers, n_batches * n_clusters, dim),
    raft::make_device_vector_view<float, int64_t>(center_norms.data(), n_batches * n_clusters),
    0.0f,
    false,
    pq_exp_tf32_square_op{},
    raft::add_op{},
    raft::identity_op{});

  // The arguments, in the order of the kernel's signature (pq_exp_export_predict.py). The cuTile calling
  // convention passes every array as: pointer, then its shape, then its strides (in elements). The
  // shapes, the strides and n_centers are int32, as declared in the export. The three tile sizes are
  // compile-time constants and are not passed.
  void* points_ptr  = const_cast<float*>(dataset);
  void* centers_ptr = const_cast<float*>(centers);
  void* norms_ptr   = center_norms.data();
  void* labels_ptr  = labels;  // uint32 labels are read as int32: the same bits for a number < 2^31

  // Not const: the addresses of these go into the void* array of kernel arguments.
  int32_t n_b = static_cast<int32_t>(n_batches);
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

  void* kernel_args[] = {
    &points_ptr,  &n_b, &n_r, &d, &points_stride0,  &points_stride1,  &one,
    &centers_ptr, &n_b, &n_c, &d, &centers_stride0, &centers_stride1, &one,
    &norms_ptr,   &n_b, &n_c,     &norms_stride0,   &one,
    &labels_ptr,  &n_b, &n_r,     &labels_stride0,  &one,
    &n_c};  // n_centers

  // One block per tile of tile_m points and per subspace. The block size (1, 1, 1) is what the
  // library passes for its cuTile kernels: the compiler decides the number of threads.
  cudaLaunchConfig_t config{};
  config.gridDim          = dim3(static_cast<unsigned int>((n_rows + module.tile_m - 1) / module.tile_m),
                        static_cast<unsigned int>(n_batches),
                        1);
  config.blockDim         = dim3(1, 1, 1);
  config.stream           = stream.get();
  config.dynamicSmemBytes = 0;
  config.numAttrs         = 0;
  config.attrs            = nullptr;
  RAFT_CUDA_TRY(cudaLaunchKernelExC(&config, module.kernel, kernel_args));
}

}  // namespace cuvs::neighbors::ivf_pq::detail
