/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * Per-call machinery of the benchmark wrappers' range searches (the caller-owned form), kept out
 * of the timed path: persistent count / status buffers with one pinned copy back per call,
 * probe margins computed once per radius vector, and an optional CUDA graph per batch size.
 */

#include <cuvs/neighbors/range_search.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cuda_rt_essentials.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace cuvs::bench {

namespace detail {
/**
 * The CUDA graphs of every range_call_state of the benchmark. Graph memory is device-wide and a
 * trim (cudaDeviceGraphMemTrim) unmaps the memory of idle graphs, so it is trimmed only when no
 * graph is left, and only in the one-executable-per-algorithm build (ANN_BENCH_BUILD_MAIN), where
 * this count covers the whole process: in the single-executable build every algorithm library may
 * have its own count, so the memory of destroyed graphs stays cached in the graph pool for later
 * graphs. The mutex serializes the trims with the captures of other threads.
 */
inline std::mutex range_graph_mutex;
inline int64_t range_live_graphs = 0;
}  // namespace detail

/** Result of one caller-owned range search call. */
struct range_call_result {
  int64_t n_neighbors  = 0;
  int64_t n_incomplete = 0;  // queries to search again: `overflow` or `incomplete`
  int64_t n_overflow   = 0;  // of which `overflow` (the output did not fit)
  int64_t n_band       = 0;  // of which `incomplete` (an internal buffer did not fit)
  int64_t n_truncated  = 0;  // queries `truncated` at the result cap (written, not searched again)
};

/**
 * State of one wrapper object's range searches. Not thread-safe: each benchmark thread uses its
 * own copy of the algorithm, and each copy its own state.
 */
template <typename QT>
class range_call_state {
 public:
  using status_t = cuvs::neighbors::range_status;

  range_call_state() = default;
  /** The result cap of the searches (`max_k`, 0: none), for the rows searched again. */
  int64_t max_k                                                = 0;
  range_call_state(const range_call_state&)                    = delete;
  auto operator=(const range_call_state&) -> range_call_state& = delete;
  ~range_call_state()
  {
    destroy_graphs();
    if (h_nst_ != nullptr) { cudaFreeHost(h_nst_); }
  }

  /**
   * Probe margins of a radius vector, computed once (the benchmark's radii do not change). The
   * cache is bounded: an open-loop run searches slices at arbitrary offsets, so its entries are
   * dropped when there are more than `kMaxCachedMargins`.
   */
  template <typename Compute>
  auto margins(const float* radii, int64_t batch, cudaStream_t stream, Compute&& compute) -> const
    float*
  {
    constexpr size_t kMaxCachedMargins = 256;
    auto key                           = std::make_pair(radii, batch);
    auto it                            = margins_.find(key);
    if (it == margins_.end()) {
      if (margins_.size() >= kMaxCachedMargins) { margins_.clear(); }  // stream-ordered frees
      it = margins_.emplace(key, rmm::device_uvector<float>(batch, stream)).first;
      compute(it->second.data());
    }
    return it->second.data();
  }

  /**
   * One call. `issue(queries, radii, margins, n_neighbors, status)` enqueues the caller-owned
   * range search on the stream of `res`; it must not synchronize. With `use_graph`, the inputs are
   * staged into fixed buffers and the call (count reset, search, copy of the count and statuses)
   * is replayed from a CUDA graph captured after one warm-up call; the workspace of `res` is then
   * a stream-ordered resource, as capture requires (graph_workspace).
   */
  template <typename Issue>
  auto call(raft::resources& res,
            bool use_graph,
            const QT* queries,
            int64_t batch,
            int64_t dim,
            const float* radii,
            const float* margins,
            int64_t n_margins,
            int64_t* row_offsets,
            int64_t* indices,
            float* distances,
            int64_t capacity,
            Issue&& issue) -> range_call_result
  {
    auto stream = raft::resource::get_cuda_stream(res).get();
    reserve(batch, dim, stream);
    auto* d_n              = reinterpret_cast<int64_t*>(d_nst_->data());
    auto* d_status         = reinterpret_cast<status_t*>(d_nst_->data() + sizeof(int64_t));
    const size_t nst_bytes = sizeof(int64_t) + batch * sizeof(status_t);
    auto enqueue           = [&](const QT* q, const float* r, const float* m) {
      RAFT_CUDA_TRY(cudaMemsetAsync(d_n, 0, sizeof(int64_t), stream));
      issue(q, r, m, d_n, d_status);
      RAFT_CUDA_TRY(
        cudaMemcpyAsync(h_nst_, d_nst_->data(), nst_bytes, cudaMemcpyDeviceToHost, stream));
    };
    if (!use_graph) {
      enqueue(queries, radii, margins);
    } else {
      if (!async_workspace_) {
        raft::resource::set_workspace_resource(
          res, cuda::mr::any_device_resource{cuda::mr::device_resource_ref{graph_workspace()}});
        async_workspace_ = true;
      }
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        q_stage_->data(), queries, batch * dim * sizeof(QT), cudaMemcpyDeviceToDevice, stream));
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        r_stage_->data(), radii, batch * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      const float* m = margins;
      if (margins != nullptr && n_margins == batch) {
        RAFT_CUDA_TRY(cudaMemcpyAsync(
          m_stage_->data(), margins, batch * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        m = m_stage_->data();
      }
      auto key = std::make_tuple(batch, row_offsets, indices, distances, capacity, n_margins, m);
      auto it  = graphs_.find(key);
      if (it == graphs_.end()) {
        // Warm-up call (lazy initialization, workspace growth), then capture. The graph's
        // allocations take their memory from the graph memory pool: return what the warm-up freed
        // first, or the device holds the call's workspace twice.
        enqueue(q_stage_->data(), r_stage_->data(), m);
        RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
        std::lock_guard<std::mutex> lock(detail::range_graph_mutex);
        RAFT_CUDA_TRY(cudaMemPoolTrimTo(graph_workspace().pool_handle(), 0));
        cudaGraph_t graph;
        RAFT_CUDA_TRY(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        try {
          enqueue(q_stage_->data(), r_stage_->data(), m);
        } catch (...) {
          // end the capture: the stream is reused by later benchmark cases
          cudaGraph_t partial = nullptr;
          if (cudaStreamEndCapture(stream, &partial) == cudaSuccess && partial != nullptr) {
            cudaGraphDestroy(partial);
          }
          throw;
        }
        RAFT_CUDA_TRY(cudaStreamEndCapture(stream, &graph));
        cudaGraphExec_t exec;
        RAFT_CUDA_TRY(cudaGraphInstantiate(&exec, graph, 0));
        RAFT_CUDA_TRY(cudaGraphDestroy(graph));
        it = graphs_.emplace(key, exec).first;
        detail::range_live_graphs++;
      }
      RAFT_CUDA_TRY(cudaGraphLaunch(it->second, stream));
    }
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    range_call_result out;
    std::memcpy(&out.n_neighbors, h_nst_, sizeof(int64_t));
    const auto* h_status = reinterpret_cast<const status_t*>(h_nst_ + sizeof(int64_t));
    for (int64_t i = 0; i < batch; i++) {
      if (h_status[i] == status_t::overflow) { out.n_overflow++; }
      if (h_status[i] == status_t::incomplete) { out.n_band++; }
      if (h_status[i] == status_t::truncated) { out.n_truncated++; }
    }
    out.n_incomplete = out.n_overflow + out.n_band;
    return out;
  }

  /** The per-query statuses of the last `call` (host memory, valid until the next call). */
  [[nodiscard]] auto last_status() const -> const status_t*
  {
    return reinterpret_cast<const status_t*>(h_nst_ + sizeof(int64_t));
  }

  /** A CSR answer on the device. */
  struct csr_rows {
    const int64_t* row_offsets = nullptr;
    const int64_t* indices     = nullptr;
    const float* distances     = nullptr;
    int64_t n_neighbors        = 0;
    int64_t n_truncated        = 0;  // rows searched again that hold `max_k` pairs
  };

  /**
   * After a call some of whose queries did not complete: search only those queries again with
   * `owning(queries, radii, margins, n)` (the owning form on a contiguous sub-batch of `n`
   * queries; it returns its CSR), and merge their rows with the rows that did complete into this
   * state's output.
   */
  template <typename Owning>
  auto search_incomplete(raft::resources& res,
                         int64_t batch,
                         int64_t dim,
                         const QT* queries,
                         const float* radii,
                         const float* margins,
                         int64_t n_margins,
                         const int64_t* row_offsets,
                         const int64_t* indices,
                         const float* distances,
                         Owning&& owning) -> csr_rows
  {
    auto stream          = raft::resource::get_cuda_stream(res).get();
    const auto* h_status = last_status();
    std::vector<int64_t> redo;
    for (int64_t i = 0; i < batch; i++) {
      if (h_status[i] == status_t::overflow || h_status[i] == status_t::incomplete) {
        redo.push_back(i);
      }
    }
    const auto n_redo = static_cast<int64_t>(redo.size());
    // Gather the queries, radii and margins of those queries (runs of consecutive rows), in the
    // workspace until they are searched.
    auto ws = raft::resource::get_workspace_resource_ref(res);
    rmm::device_uvector<QT> g_q(n_redo * dim, stream, ws);
    rmm::device_uvector<float> g_r(n_redo, stream, ws);
    rmm::device_uvector<float> g_m(n_redo, stream, ws);
    for (int64_t k = 0; k < n_redo;) {
      int64_t e = k + 1;
      while (e < n_redo && redo[e] == redo[e - 1] + 1) {
        e++;
      }
      const int64_t i0 = redo[k], n = e - k;
      RAFT_CUDA_TRY(cudaMemcpyAsync(g_q.data() + k * dim,
                                    queries + i0 * dim,
                                    n * dim * sizeof(QT),
                                    cudaMemcpyDeviceToDevice,
                                    stream));
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        g_r.data() + k, radii + i0, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      if (margins != nullptr && n_margins == batch) {
        RAFT_CUDA_TRY(cudaMemcpyAsync(
          g_m.data() + k, margins + i0, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
      }
      k = e;
    }
    const float* m = margins == nullptr ? nullptr : (n_margins == batch ? g_m.data() : margins);
    csr_rows sub   = owning(g_q.data(), g_r.data(), m, n_redo);
    // Plan the merged rows on the host.
    std::vector<int64_t> h_off(batch + 1), h_sub(n_redo + 1), h_out(batch + 1, 0);
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      h_off.data(), row_offsets, (batch + 1) * sizeof(int64_t), cudaMemcpyDeviceToHost, stream));
    RAFT_CUDA_TRY(cudaMemcpyAsync(h_sub.data(),
                                  sub.row_offsets,
                                  (n_redo + 1) * sizeof(int64_t),
                                  cudaMemcpyDeviceToHost,
                                  stream));
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    int64_t n_capped = 0;  // rows searched again at the cap (their statuses are not returned)
    for (int64_t i = 0, k = 0; i < batch; i++) {
      int64_t len = 0;
      if (k < n_redo && redo[k] == i) {
        len = h_sub[k + 1] - h_sub[k];
        if (max_k > 0 && len >= max_k) { n_capped++; }
        k++;
      } else {
        len = h_off[i + 1] - h_off[i];
      }
      h_out[i + 1] = h_out[i] + len;
    }
    const int64_t total = h_out[batch];
    // The merged rows outlive the call. In graph mode they come from the graph calls' pool, so
    // that the re-searches take nothing from the device resource but their result (a pool
    // resource that grows by its own size when an allocation misses can otherwise take the memory
    // the graphs need); else from the device resource, outside the limited workspace.
    auto merged = [&](auto... mr) {
      m_off_.emplace(batch + 1, stream, mr...);
      m_idx_.emplace(std::max<int64_t>(total, 1), stream, mr...);
      m_dist_.emplace(std::max<int64_t>(total, 1), stream, mr...);
    };
    if (async_workspace_) {
      merged(cuda::mr::device_resource_ref{graph_workspace()});
    } else {
      merged();
    }
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      m_off_->data(), h_out.data(), (batch + 1) * sizeof(int64_t), cudaMemcpyHostToDevice, stream));
    auto copy_rows = [&](const int64_t* src_i,
                         const float* src_d,
                         int64_t from,
                         int64_t to,
                         int64_t n) {
      if (n == 0) { return; }
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        m_idx_->data() + to, src_i + from, n * sizeof(int64_t), cudaMemcpyDeviceToDevice, stream));
      RAFT_CUDA_TRY(cudaMemcpyAsync(
        m_dist_->data() + to, src_d + from, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    };
    // Runs of completed rows come from the call's output, the other rows from the sub-batch.
    for (int64_t i = 0, k = 0; i < batch;) {
      if (k < n_redo && redo[k] == i) {
        copy_rows(sub.indices, sub.distances, h_sub[k], h_out[i], h_sub[k + 1] - h_sub[k]);
        k++;
        i++;
      } else {
        int64_t e = i + 1;
        while (e < batch && !(k < n_redo && redo[k] == e)) {
          e++;
        }
        copy_rows(indices, distances, h_off[i], h_out[i], h_off[e] - h_off[i]);
        i = e;
      }
    }
    RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
    return {m_off_->data(), m_idx_->data(), m_dist_->data(), total, n_capped};
  }

 private:
  /**
   * The stream-ordered workspace of the graph calls (process lifetime: the handles keep a
   * reference to it). Allocations captured in a graph become graph memory nodes, which take their
   * memory from CUDA's graph memory pool, not from this pool: `call` trims this pool after the
   * warm-up, so that the graph can map the memory the warm-up freed. The pool keeps the memory of
   * the calls outside the graphs (the re-searches), as a release threshold of 0 would cost them a
   * new mapping per call.
   */
  static auto graph_workspace() -> rmm::mr::cuda_async_memory_resource&
  {
    static auto* mr = new rmm::mr::cuda_async_memory_resource();
    return *mr;
  }

  void reserve(int64_t batch, int64_t dim, cudaStream_t stream)
  {
    if (batch <= batch_ && dim == dim_) { return; }
    batch_                 = std::max(batch, batch_);
    dim_                   = dim;
    const size_t nst_bytes = sizeof(int64_t) + batch_ * sizeof(status_t);
    d_nst_.emplace(nst_bytes, stream);
    q_stage_.emplace(batch_ * dim_, stream);
    r_stage_.emplace(batch_, stream);
    m_stage_.emplace(batch_, stream);
    if (h_nst_ != nullptr) { RAFT_CUDA_TRY(cudaFreeHost(h_nst_)); }
    RAFT_CUDA_TRY(cudaMallocHost(&h_nst_, nst_bytes));
    destroy_graphs();
  }

  /**
   * Destroy this state's graphs, and return the device's graph memory when no graph of any state is
   * left (see detail::range_live_graphs for the build where it does).
   */
  void destroy_graphs() noexcept
  {
    if (graphs_.empty()) { return; }
    std::lock_guard<std::mutex> lock(detail::range_graph_mutex);
    for (auto& [key, exec] : graphs_) {
      cudaGraphExecDestroy(exec);
    }
    detail::range_live_graphs -= static_cast<int64_t>(graphs_.size());
    graphs_.clear();
#ifdef ANN_BENCH_BUILD_MAIN
    int dev = 0;
    if (detail::range_live_graphs == 0 && cudaGetDevice(&dev) == cudaSuccess) {
      cudaDeviceGraphMemTrim(dev);
    }
#endif
  }

  struct pair_hash {
    auto operator()(const std::pair<const float*, int64_t>& p) const -> size_t
    {
      return std::hash<const void*>{}(p.first) ^ (std::hash<int64_t>{}(p.second) << 1);
    }
  };

  int64_t batch_ = 0;
  int64_t dim_   = 0;
  std::optional<rmm::device_uvector<uint8_t>> d_nst_;
  std::optional<rmm::device_uvector<QT>> q_stage_;
  std::optional<rmm::device_uvector<float>> r_stage_;
  std::optional<rmm::device_uvector<float>> m_stage_;
  // The merged output of `search_incomplete`.
  std::optional<rmm::device_uvector<int64_t>> m_off_;
  std::optional<rmm::device_uvector<int64_t>> m_idx_;
  std::optional<rmm::device_uvector<float>> m_dist_;
  uint8_t* h_nst_       = nullptr;
  bool async_workspace_ = false;
  std::unordered_map<std::pair<const float*, int64_t>, rmm::device_uvector<float>, pair_hash>
    margins_;
  std::map<std::tuple<int64_t, int64_t*, int64_t*, float*, int64_t, int64_t, const float*>,
           cudaGraphExec_t>
    graphs_;
};

}  // namespace cuvs::bench
