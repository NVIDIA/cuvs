/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Multi-CTA search with int64 output selects the final top-k into scratch space at the end of
// its intermediate index buffer. That space was sized for 32 indices per query instead of k, so
// any k > 32 wrote past the buffer. The test puts a canary-filled guard after every allocation
// made during the search and checks it when the allocation is freed.

#include <gtest/gtest.h>

#include "../ann_cagra.cuh"
#include "../cagra_padded_build_helpers.cuh"

#include <cuvs/neighbors/cagra.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_resources.hpp>

#include <rmm/mr/callback_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>

#include <algorithm>
#include <cstdint>
#include <optional>
#include <vector>

namespace cuvs::neighbors::cagra {

namespace {

constexpr std::size_t kGuardBytes = 4096;
constexpr unsigned char kCanary   = 0xA5;

struct guard_state {
  std::optional<rmm::device_async_resource_ref> upstream;
  std::size_t violations = 0;
};

void* guarded_allocate(cuda::stream_ref stream, std::size_t bytes, std::size_t align, void* arg)
{
  auto* state = static_cast<guard_state*>(arg);
  auto* ptr   = static_cast<char*>(state->upstream->allocate(stream, bytes + kGuardBytes, align));
  RAFT_CUDA_TRY(cudaMemsetAsync(ptr + bytes, kCanary, kGuardBytes, stream.get()));
  return ptr;
}

void guarded_deallocate(
  cuda::stream_ref stream, void* ptr, std::size_t bytes, std::size_t align, void* arg)
{
  auto* state = static_cast<guard_state*>(arg);
  std::vector<unsigned char> guard(kGuardBytes);
  if (cudaMemcpyAsync(guard.data(),
                      static_cast<char*>(ptr) + bytes,
                      kGuardBytes,
                      cudaMemcpyDeviceToHost,
                      stream.get()) != cudaSuccess ||
      cudaStreamSynchronize(stream.get()) != cudaSuccess ||
      !std::all_of(guard.begin(), guard.end(), [](auto b) { return b == kCanary; })) {
    state->violations++;
  }
  state->upstream->deallocate(stream, ptr, bytes + kGuardBytes, align);
}

}  // namespace

class AnnCagraBugMultiCtaTopkOverflow
  : public ::testing::TestWithParam<std::pair<int64_t, int64_t>> {  // k, n_queries
 protected:
  void run()
  {
    const auto [k, n_queries] = GetParam();
    raft::resources res;
    raft::random::RngState r(1234ULL);

    auto dataset = raft::make_device_matrix<float, int64_t>(res, n_samples, n_dim);
    auto queries = raft::make_device_matrix<float, int64_t>(res, n_queries, n_dim);
    InitDataset(res, dataset.data_handle(), n_samples, n_dim, metric, r);
    InitDataset(res, queries.data_handle(), n_queries, n_dim, metric, r);
    auto neighbors = raft::make_device_matrix<int64_t, int64_t>(res, n_queries, k);
    auto distances = raft::make_device_matrix<float, int64_t>(res, n_queries, k);

    cagra::index_params index_params;
    index_params.graph_degree              = 32;
    index_params.intermediate_graph_degree = 64;
    cuvs::neighbors::test::padded_device_matrix_for_cagra<float> padded(
      res, raft::make_const_mdspan(dataset.view()));
    auto index = cagra::build(res, index_params, padded.view);
    raft::resource::sync_stream(res);

    cagra::search_params search_params;
    search_params.algo       = cagra::search_algo::MULTI_CTA;
    search_params.itopk_size = 256;

    // The swap moves the current resource into `previous`, so the guard allocates from that.
    guard_state state;
    auto previous = rmm::mr::set_current_device_resource(
      rmm::mr::callback_memory_resource{guarded_allocate, guarded_deallocate, &state, &state});
    state.upstream.emplace(previous);
    {
      // Restore the previous resource even if the search throws, so later tests don't allocate
      // through a guard whose state is gone.
      struct restore_resource {
        decltype(previous)& saved;
        ~restore_resource() { rmm::mr::set_current_device_resource(std::move(saved)); }
      } restore{previous};
      cagra::search(res,
                    search_params,
                    index,
                    raft::make_const_mdspan(queries.view()),
                    neighbors.view(),
                    distances.view());
      raft::resource::sync_stream(res);
    }

    EXPECT_EQ(state.violations, 0u) << "the search wrote past the end of an allocation";
  }

  constexpr static int64_t n_samples                   = 10000;
  constexpr static int64_t n_dim                       = 32;
  constexpr static cuvs::distance::DistanceType metric = cuvs::distance::DistanceType::L2Expanded;
};

TEST_P(AnnCagraBugMultiCtaTopkOverflow, AnnCagraBugMultiCtaTopkOverflow) { this->run(); }

INSTANTIATE_TEST_CASE_P(AnnCagraBugMultiCtaTopkOverflowReproducer,
                        AnnCagraBugMultiCtaTopkOverflow,
                        ::testing::Values(std::pair<int64_t, int64_t>{32, 7},
                                          std::pair<int64_t, int64_t>{33, 7},
                                          std::pair<int64_t, int64_t>{100, 1},
                                          std::pair<int64_t, int64_t>{100, 64}));

}  // namespace cuvs::neighbors::cagra
