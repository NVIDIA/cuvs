// Experiment harness, batched predict: the nearest center of every row of every subspace.
// Not part of the library. Included by pq_exp_new.cuh (and so by pq_exp_main.cu).
// It chooses the backend of top_1_nn (pq_exp_top_1_nn.cuh): unfused (GEMM + reduction) or cuTile
// (fused kernel, PQ_EXP_PREDICT=cutile).
#pragma once

#include "ivf_pq_build.cuh"
#include "pq_exp_top_1_nn.cuh"  // top_1_nn_unfused_batched, top_1_nn_cutile_batched

#include <cstdlib>
#include <cstring>
#include <optional>

namespace cuvs::neighbors::ivf_pq::detail {

// Batched predict (kmeans_balanced.cuh:676), for PQ only: float data, L2Expanded, not packed, so it
// is not a template and has no mapping_op. Every array has a leading batch dimension:
//   centers [n_batches, n_clusters, dim], dataset [n_batches, n_rows, dim], labels [n_batches, n_rows]
// (dataset_norm, [n_batches, n_rows], is not used yet.) The unfused and the cuTile backends are
// written (PQ_EXP_PREDICT=cutile selects cuTile, see below); the Cutlass one is not. Without
// PQ_EXP_PREDICT, unfused is chosen.
inline void predict_batched(const raft::resources& handle,
                            const cuvs::cluster::kmeans::balanced_params& params,
                            int64_t n_batches,
                            const float* centers,
                            int64_t n_clusters,
                            int64_t dim,
                            const float* dataset,
                            const float* dataset_norm,
                            int64_t n_rows,
                            uint32_t* labels,
                            std::optional<rmm::device_async_resource_ref> mr = std::nullopt)
{
  RAFT_EXPECTS(params.metric == cuvs::distance::DistanceType::L2Expanded,
               "predict_batched only supports L2Expanded");
  RAFT_EXPECTS(!params.is_packed_binary, "predict_batched does not support packed binary data");

  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "predict_batched(%zu, %zu, %zu)",
    static_cast<size_t>(n_batches),
    static_cast<size_t>(n_rows),
    static_cast<size_t>(n_clusters));
  auto mem_res = mr.value_or(raft::resource::get_workspace_resource_ref(handle));
  if (n_batches == 0 || n_rows == 0) { return; }

  // The backend, chosen like in probe_top_1_nn (fused_distance_nn-inl.cuh:796-813): cutile if it is
  // available, else cutlass if it is available, otherwise unfused. Our checks: cuTile only when
  // PQ_EXP_PREDICT=cutile (it then needs PQ_EXP_CUBIN); cutlass is never available (not written). The
  // library's is_top_1_nn_backend_available cannot be used here: it needs CUVS_CUTILE_ENABLED, which
  // is not defined in this test target.
  using cuvs::distance::detail::Top1nnBackend;
  bool cutile_available = false;
#if CUDART_VERSION >= 13000
  // PQ_EXP_PREDICT=cutile asks for the cuTile kernel; anything else (or nothing) keeps unfused.
  const char* predict_env = std::getenv("PQ_EXP_PREDICT");
  cutile_available        = predict_env != nullptr && std::strcmp(predict_env, "cutile") == 0;
#endif
  bool cutlass_available = false;  // (not written)
  const Top1nnBackend backend = cutile_available
                                  ? Top1nnBackend::Cutile
                                  : (cutlass_available ? Top1nnBackend::Cutlass
                                                       : Top1nnBackend::Unfused);

  // The norms (minClusterDistanceCompute.cu:246-247). The points' norms are left out for now. The
  // centers' norms are computed inside top_1_nn_unfused_batched; how they are computed (plain float
  // or TF32) depends on the backend.
  [[maybe_unused]] const float* y_norm = nullptr;

  // The equivalent of the dispatch in top_1_nn (fused_distance_nn-inl.cuh:961-1010).
  switch (backend) {
    case Top1nnBackend::Unfused:
      top_1_nn_unfused_batched(
        handle, n_batches, centers, n_clusters, dim, dataset, n_rows, labels, mem_res);
      break;
    case Top1nnBackend::Cutile:
      top_1_nn_cutile_batched(
        handle, n_batches, centers, n_clusters, dim, dataset, n_rows, labels, mem_res);
      break;
    case Top1nnBackend::Cutlass: RAFT_FAIL("predict_batched: this backend is not written yet");
    case Top1nnBackend::Auto: RAFT_FAIL("predict_batched: the backend was not resolved");
  }
}

}  // namespace cuvs::neighbors::ivf_pq::detail
