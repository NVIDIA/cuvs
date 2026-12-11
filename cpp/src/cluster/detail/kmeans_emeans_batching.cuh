/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <raft/core/pinned_mdarray.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/matrix/gather.cuh>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <vector>

namespace cuvs::cluster::kmeans::detail {

// Match the reference's independent per-epoch seed policy, not its PyTorch-specific PRNG.
// Rebuild [0,n) before shuffling: epoch e must not depend on the preceding epoch's length.
template <typename IdxT>
void emeans_shuffle_order(std::vector<IdxT>& order, uint64_t seed, uint64_t epoch)
{
  std::iota(order.begin(), order.end(), IdxT{0});
  std::mt19937 rng(static_cast<uint32_t>(seed * 1000003 + epoch));
  std::shuffle(order.begin(), order.end(), rng);
}

/** Epoch permutations index the source; only a bounded batch of values is materialized.
 * For example, order=[4,1,3,0,2] and physical_rows=2 gathers [x4,x1], [x3,x0], [x2].
 * The optimizer may combine these chunks into a larger logical minibatch before updating.
 * Host input reuses one pinned staging buffer; device input is gathered on the caller's stream.
 */
template <typename DataT, typename IdxT, bool DataOnDevice>
class emeans_batch_loader {
 public:
  emeans_batch_loader(
    raft::resources const& handle, const DataT* input, IdxT rows, IdxT dim, IdxT physical_rows)
    : input_(input),
      rows_(rows),
      dim_(dim),
      physical_rows_(physical_rows),
      host_order_(rows),
      order_(DataOnDevice ? rows : 0, raft::resource::get_cuda_stream(handle)),
      batch_(std::size_t(physical_rows) * dim, raft::resource::get_cuda_stream(handle))
  {
    if constexpr (!DataOnDevice) {
      staging_.emplace(raft::make_pinned_vector<DataT, std::size_t>(handle, batch_.size()));
    }
    RAFT_CUDA_TRY(cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming));
  }

  emeans_batch_loader(emeans_batch_loader const&)                    = delete;
  auto operator=(emeans_batch_loader const&) -> emeans_batch_loader& = delete;

  ~emeans_batch_loader()
  {
    // Host permutation/staging storage must outlive its final H2D, including on exceptions.
    if (copied_) {
      if (copy_pending_) { RAFT_CUDA_TRY_NO_THROW(cudaEventSynchronize(copied_)); }
      RAFT_CUDA_TRY_NO_THROW(cudaEventDestroy(copied_));
    }
  }

  void start_epoch(raft::resources const& handle, uint64_t seed, uint64_t epoch)
  {
    // The previous epoch may still be reading its permutation or pinned staging buffer.
    raft::resource::sync_stream(handle);
    emeans_shuffle_order(host_order_, seed, epoch);
    if constexpr (DataOnDevice) {
      raft::update_device(
        order_.data(), host_order_.data(), rows_, raft::resource::get_cuda_stream(handle));
      RAFT_CUDA_TRY(cudaEventRecord(copied_, raft::resource::get_cuda_stream(handle).get()));
      copy_pending_ = true;
    }
  }

  [[nodiscard]] IdxT physical_rows() const { return physical_rows_; }
  [[nodiscard]] const IdxT* device_order() const { return order_.data(); }

  const DataT* gather(raft::resources const& handle, IdxT offset, IdxT rows)
  {
    RAFT_EXPECTS(offset >= 0 && rows > 0 && rows <= physical_rows_ && rows <= rows_ - offset,
                 "Invalid shuffled e-means batch");
    const auto stream = raft::resource::get_cuda_stream(handle);
    if constexpr (DataOnDevice) {
      // Use wide address arithmetic even when the caller's row indices are int32.
      raft::matrix::gather(input_,
                           int64_t(dim_),
                           int64_t(rows_),
                           order_.data() + offset,
                           int64_t(rows),
                           batch_.data(),
                           stream.get());
    } else {
      if (copy_pending_) { RAFT_CUDA_TRY(cudaEventSynchronize(copied_)); }
      auto* destination = staging_->data_handle();
      for (IdxT row = 0; row < rows; ++row) {
        std::memcpy(destination + std::size_t(row) * dim_,
                    input_ + std::size_t(host_order_[offset + row]) * dim_,
                    std::size_t(dim_) * sizeof(DataT));
      }
      raft::update_device(batch_.data(), destination, std::size_t(rows) * dim_, stream);
      RAFT_CUDA_TRY(cudaEventRecord(copied_, stream.get()));
      copy_pending_ = true;
    }
    return batch_.data();
  }

 private:
  const DataT* input_;
  IdxT rows_, dim_, physical_rows_;
  std::vector<IdxT> host_order_;
  rmm::device_uvector<IdxT> order_;
  rmm::device_uvector<DataT> batch_;
  std::optional<raft::pinned_vector<DataT, std::size_t>> staging_;
  cudaEvent_t copied_ = nullptr;
  bool copy_pending_  = false;
};

}  // namespace cuvs::cluster::kmeans::detail
