/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#define CUVS_NN_DESCENT_GNND_INST
#pragma GCC visibility push(default)
#include <cuda_fp16.h>
#pragma GCC visibility pop

#include "detail/nn_descent_bbq_host.hpp"
#include "detail/nn_descent_bbq_kernels.hpp"
#include "detail/nn_descent_local_join.hpp"
#include "detail/nn_descent_types.hpp"
#include <cstddef>
#include <cuda_fp16.h>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/nn_descent.hpp>
#include <neighbors/detail/nn_descent_gnnd.hpp>
#include <neighbors/nn_descent.cuh>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/logger.hpp>
#include <raft/core/operators.hpp>
#include <raft/util/cudart_utils.hpp>
#include <utility>
#include <vector_types.h>

namespace cuvs::neighbors::detail::reachability {
using std::max;
//  Functor to post-process distances into reachability space
template <typename value_idx, typename value_t>
struct ReachabilityPostProcess {
  __device__ __forceinline__ value_t operator()(value_t value, value_idx row, value_idx col) const
  {
    return max(core_dists[col], max(core_dists[row], alpha * value));
  }

  const value_t* core_dists;
  value_t alpha;
  size_t n;  // size of core_dists array
};

}  // namespace cuvs::neighbors::detail::reachability

namespace {

using data_t  = float;
using index_t = uint32_t;

}  // namespace

namespace cuvs::neighbors::nn_descent {

namespace detail {

void launch_local_join_half_identity(cudaStream_t stream,
                                     size_t nrow,
                                     bool use_simt,
                                     const int* graph_new,
                                     const int* rev_graph_new,
                                     const int2* sizes_new,
                                     const int* graph_old,
                                     const int* rev_graph_old,
                                     const int2* sizes_old,
                                     const half* data,
                                     size_t ndim,
                                     InternalID_t<int>* graph_buffer,
                                     DistData_t* dists_buffer,
                                     int* locks,
                                     DistData_t* l2_norms,
                                     cuvs::distance::DistanceType metric)
{
  launch_local_join(stream,
                    nrow,
                    use_simt,
                    graph_new,
                    rev_graph_new,
                    sizes_new,
                    graph_old,
                    rev_graph_old,
                    sizes_old,
                    data,
                    ndim,
                    graph_buffer,
                    dists_buffer,
                    locks,
                    l2_norms,
                    metric,
                    nullptr,
                    1.0f,
                    0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_local_join_uint8_identity(cudaStream_t stream,
                                      size_t nrow,
                                      bool use_simt,
                                      const int* graph_new,
                                      const int* rev_graph_new,
                                      const int2* sizes_new,
                                      const int* graph_old,
                                      const int* rev_graph_old,
                                      const int2* sizes_old,
                                      const uint8_t* data,
                                      size_t ndim,
                                      InternalID_t<int>* graph_buffer,
                                      DistData_t* dists_buffer,
                                      int* locks,
                                      DistData_t* l2_norms,
                                      cuvs::distance::DistanceType metric)
{
  launch_local_join(stream,
                    nrow,
                    use_simt,
                    graph_new,
                    rev_graph_new,
                    sizes_new,
                    graph_old,
                    rev_graph_old,
                    sizes_old,
                    data,
                    ndim,
                    graph_buffer,
                    dists_buffer,
                    locks,
                    l2_norms,
                    metric,
                    nullptr,
                    1.0f,
                    0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

void launch_local_join_int8_identity(cudaStream_t stream,
                                     size_t nrow,
                                     bool use_simt,
                                     const int* graph_new,
                                     const int* rev_graph_new,
                                     const int2* sizes_new,
                                     const int* graph_old,
                                     const int* rev_graph_old,
                                     const int2* sizes_old,
                                     const int8_t* data,
                                     size_t ndim,
                                     InternalID_t<int>* graph_buffer,
                                     DistData_t* dists_buffer,
                                     int* locks,
                                     DistData_t* l2_norms,
                                     cuvs::distance::DistanceType metric)
{
  launch_local_join(stream,
                    nrow,
                    use_simt,
                    graph_new,
                    rev_graph_new,
                    sizes_new,
                    graph_old,
                    rev_graph_old,
                    sizes_old,
                    data,
                    ndim,
                    graph_buffer,
                    dists_buffer,
                    locks,
                    l2_norms,
                    metric,
                    nullptr,
                    1.0f,
                    0);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <>
template <typename DistEpilogue_t>
void GNND<const float, int>::local_join(cudaStream_t stream, DistEpilogue_t dist_epilogue)
{
  fill_device_buffer_dispatch(
    stream, dists_buffer_.data_handle(), dists_buffer_.size(), std::numeric_limits<float>::max());

  // Kernel dispatch logic, based on the effective distance-computation dtype (which depends on
  // the input dtype and dist_comp_dtype):
  //   fp32 dist (only fp32 input, dist_comp_dtype == FP32 or AUTO with dim <= 16) -> SIMT: scalar
  //     element-wise distance computation in fp32.
  //   fp16 dist (everything else: fp16/int8/uint8 input, or fp32 input with dist_comp_dtype ==
  //     FP16 or AUTO with dim > 16) -> WMMA (tensor-core accelerated dot product). Non-fp16
  //     dtypes are converted to fp16 on-the-fly while loading into shared memory; for fp32 host
  //     input this conversion happens earlier at copy-in time (see d_data_half_).
  //   L1 distance for any input -> SIMT (L1 needs element-wise ops, can't use tensor cores).
  using DCT = cuvs::neighbors::nn_descent::DIST_COMP_DTYPE;
  bool use_fp16_dist =
    std::is_same_v<input_t, float> && (build_config_.dist_comp_dtype == DCT::FP16 ||
                                       (build_config_.dist_comp_dtype == DCT::AUTO && ndim_ > 16));
  bool use_simt = (std::is_same_v<input_t, float> && !use_fp16_dist) ||
                  build_config_.metric == cuvs::distance::DistanceType::L1;

  auto launch_kernel = [&](auto* typed_ptr) {
    const float* core_dists = nullptr;
    float alpha             = 1.0f;
    size_t n                = 0;
    if constexpr (!std::is_same_v<DistEpilogue_t, raft::identity_op>) {
      core_dists = dist_epilogue.core_dists;
      alpha      = dist_epilogue.alpha;
      n          = dist_epilogue.n;
    }
    launch_local_join(stream,
                      nrow_,
                      use_simt,
                      graph_.h_graph_new.data_handle(),
                      h_rev_graph_new_.data_handle(),
                      d_list_sizes_new_.data_handle(),
                      h_graph_old_.data_handle(),
                      h_rev_graph_old_.data_handle(),
                      d_list_sizes_old_.data_handle(),
                      typed_ptr,
                      ndim_,
                      graph_buffer_.data_handle(),
                      dists_buffer_.data_handle(),
                      d_locks_.data_handle(),
                      l2_norms_.data_handle(),
                      build_config_.metric,
                      core_dists,
                      alpha,
                      n);
    RAFT_CUDA_TRY(cudaPeekAtLastError());
  };
  if constexpr (std::is_same_v<input_t, float>) {
    if (d_data_half_.has_value()) {
      // Host fp32 input was downcast to a device-side fp16 buffer because distances are computed in
      // fp16 (dist_comp_dtype == FP16, or AUTO with dim > 16).
      launch_kernel(static_cast<const half*>(d_data_ptr_));
      return;
    }
  }
  // Data stored as input_t: device data used directly, or host data copied as-is.
  launch_kernel(static_cast<const input_t*>(d_data_ptr_));
}

}  // namespace detail

template class CUVS_EXPORT detail::GNND<const data_t, int>;

template void detail::GNND<const data_t, int>::build<
  cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, data_t>>(
  const data_t* data,
  const int nrow,
  int* output_graph,
  bool return_distances,
  float* output_distances,
  cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, data_t> dist_epilogue);
template void detail::GNND<const data_t, int>::local_join<
  cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, data_t>>(
  cudaStream_t stream,
  cuvs::neighbors::detail::reachability::ReachabilityPostProcess<int, data_t> dist_epilogue);

template void detail::GNND<const data_t, int>::build<raft::identity_op>(
  const data_t* data,
  const int nrow,
  int* output_graph,
  bool return_distances,
  float* output_distances,
  raft::identity_op dist_epilogue);
template void detail::GNND<const data_t, int>::build<raft::identity_op>(
  cuvs::neighbors::device_bbq_dataset_view<std::remove_const_t<data_t>, int64_t> document,
  std::optional<cuvs::neighbors::device_bbq_dataset_view<std::remove_const_t<data_t>, int64_t>>
    query,
  int* output_graph,
  bool return_distances,
  float* output_distances,
  raft::identity_op dist_epilogue);
template void detail::GNND<const data_t, int>::local_join<raft::identity_op>(
  cudaStream_t stream, raft::identity_op dist_epilogue);

}  // namespace cuvs::neighbors::nn_descent

namespace cuvs::neighbors::nn_descent {

index_params::index_params(size_t graph_degree, cuvs::distance::DistanceType metric)
{
  this->graph_degree              = graph_degree;
  this->intermediate_graph_degree = 1.5 * graph_degree;
  this->metric                    = metric;
}
}  // namespace cuvs::neighbors::nn_descent

namespace cuvs::neighbors::nn_descent::detail {

using cuvs::preprocessing::quantize::bbq::bbq_code_layout;
using cuvs::preprocessing::quantize::bbq::detail::bbq_encoding_view_t;
CUVS_EXPORT void validate_bbq_local_join_layouts(bbq_code_layout d_layout,
                                                 bbq_code_layout q_layout,
                                                 bbq_encoding_view_t d_view,
                                                 bbq_encoding_view_t q_view,
                                                 int64_t dim)
{
  const bool self_join = d_layout == q_layout;
  RAFT_EXPECTS(self_join || cuvs::preprocessing::quantize::bbq::detail::is_asymmetric_layout_pair(
                              d_layout, q_layout),
               "Unsupported BBQ layout pair for asymmetric local join. Supported: "
               "packed_1b x packed_4b (tensor core); packed_1b x transposed_2b, "
               "packed_1b x transposed_4b, transposed_2b x transposed_4b (SIMT).");

  auto check_row_len = [](bbq_encoding_view_t view, bbq_code_layout layout) {
    const auto len     = static_cast<uint32_t>(view.codes.extent(1));
    const int n_planes = bbq_raw::get_code_planes(bbq_raw::to_layout(layout));
    RAFT_EXPECTS(len % (4u * static_cast<uint32_t>(n_planes)) == 0,
                 "BBQ local join requires the encoded row length to be a multiple of 4*n_planes "
                 "for 32-bit aligned plane loads, got %u with n_planes = %d",
                 len,
                 n_planes);
  };
  check_row_len(d_view, d_layout);
  check_row_len(q_view, q_layout);
  RAFT_EXPECTS(dim % 32 == 0,
               "BBQ local join requires dataset dim to be a multiple of 32, got %lld",
               static_cast<long long>(dim));
}

CUVS_EXPORT void check_bbq_wmma_arch()
{
  cudaFuncAttributes attributes{};
  RAFT_CUDA_TRY(bbq_wmma_arch(&attributes));
  RAFT_EXPECTS(
    attributes.ptxVersion >= 75,
    "The BBQ packed_4b layout requires int4 tensor cores (compute capability 7.5 or newer), but "
    "the local join kernel resolves to %d.%d here. Use transposed_4b for 4-bit codes instead.",
    attributes.ptxVersion / 10,
    attributes.ptxVersion % 10);
}

template <typename Index_t, typename DistEpilogue_t>
void launch_local_join_bbq(cudaStream_t stream,
                           size_t nrow,
                           const Index_t* graph_new,
                           const Index_t* rev_graph_new,
                           const int2* sizes_new,
                           const Index_t* graph_old,
                           const Index_t* rev_graph_old,
                           const int2* sizes_old,
                           bbq_encoding_view_t dataset_document,
                           bbq_encoding_view_t dataset_query,
                           bbq_code_layout d_layout,
                           bbq_code_layout q_layout,
                           uint32_t quantizer_dim,
                           raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
                           InternalID_t<Index_t>* graph,
                           DistData_t* dists,
                           int* locks,
                           cuvs::distance::DistanceType metric,
                           DistEpilogue_t dist_epilogue)
{
  RAFT_CUDA_TRY(launch_bbq_join(stream,
                                nrow,
                                graph_new,
                                rev_graph_new,
                                sizes_new,
                                graph_old,
                                rev_graph_old,
                                sizes_old,
                                bbq_raw::to_encoding(dataset_document),
                                bbq_raw::to_encoding(dataset_query),
                                bbq_raw::to_layout(d_layout),
                                bbq_raw::to_layout(q_layout),
                                quantizer_dim,
                                centroid_norm_sq.data_handle(),
                                graph,
                                dists,
                                locks,
                                metric));
}

template CUVS_EXPORT void launch_local_join_bbq<int, raft::identity_op>(
  cudaStream_t stream,
  size_t nrow,
  const int* graph_new,
  const int* rev_graph_new,
  const int2* sizes_new,
  const int* graph_old,
  const int* rev_graph_old,
  const int2* sizes_old,
  bbq_encoding_view_t dataset_document,
  bbq_encoding_view_t dataset_query,
  bbq_code_layout d_layout,
  bbq_code_layout q_layout,
  uint32_t quantizer_dim,
  raft::device_scalar_view<const float, int64_t> centroid_norm_sq,
  InternalID_t<int>* graph,
  DistData_t* dists,
  int* locks,
  cuvs::distance::DistanceType metric,
  raft::identity_op dist_epilogue);

template <typename DataT>
CUVS_EXPORT void check_bbq_asymmetric_pair(
  raft::resources const& res,
  cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> document,
  cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t> query)
{
  cuvs::preprocessing::quantize::bbq::detail::check_asymmetric_pair<DataT>(res, document, query);
}

#define CUVS_INST_BBQ_CHECK_ASYMMETRIC(DataT)                 \
  template CUVS_EXPORT void check_bbq_asymmetric_pair<DataT>( \
    raft::resources const&,                                   \
    cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>, \
    cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>);

CUVS_INST_BBQ_CHECK_ASYMMETRIC(float);
CUVS_INST_BBQ_CHECK_ASYMMETRIC(half);
CUVS_INST_BBQ_CHECK_ASYMMETRIC(int8_t);
CUVS_INST_BBQ_CHECK_ASYMMETRIC(uint8_t);

#undef CUVS_INST_BBQ_CHECK_ASYMMETRIC

}  // namespace cuvs::neighbors::nn_descent::detail

using namespace raft;
namespace cuvs::neighbors::nn_descent {

/**
 * @brief Test if we have enough GPU memory to run NN descent algorithm.
 * *
 * @param res
 * @param dataset shape of the dataset
 * @param idx_size the size of index type in bytes
 * @return true if enough GPU memory could be allocated
 * @return false otherwise
 */
bool has_enough_device_memory(raft::resources const& res,
                              raft::matrix_extent<int64_t> dataset,
                              size_t idx_size)
{
  using DistData_t = float;
  try {
    auto d_data_ = raft::make_device_matrix<__half, size_t, raft::row_major>(
      res, dataset.extent(0), dataset.extent(1));
    auto l2_norms_     = raft::make_device_vector<DistData_t, size_t>(res, dataset.extent(0));
    auto graph_buffer_ = raft::make_device_vector<uint32_t, size_t>(
      res, dataset.extent(0) * idx_size * detail::DEGREE_ON_DEVICE);

    auto dists_buffer_ = raft::make_device_matrix<DistData_t, size_t, raft::row_major>(
      res, dataset.extent(0), detail::DEGREE_ON_DEVICE);

    auto d_locks_ = raft::make_device_vector<int, size_t>(res, dataset.extent(0));

    auto d_list_sizes_new_ = raft::make_device_vector<int2, size_t>(res, dataset.extent(0));
    auto d_list_sizes_old_ = raft::make_device_vector<int2, size_t>(res, dataset.extent(0));
    RAFT_LOG_DEBUG("Sufficient memory for NN descent");
    return true;
  } catch (std::bad_alloc& e) {
    RAFT_LOG_DEBUG("Insufficient memory for NN descent");
    return false;
  } catch (raft::logic_error& e) {
    RAFT_LOG_DEBUG("Insufficient memory for NN descent (logic error)");
    return false;
  }
}

std::pair<size_t, size_t> build_mem_usage(raft::resources const& res,
                                          raft::matrix_extent<int64_t> dataset,
                                          size_t graph_degree,
                                          size_t idx_size)
{
  // Mirror the persistent allocations of the GNND solver so that this estimate
  // and the actual build stay in sync. See detail::GNND<>::GNND and
  // has_enough_device_memory above for the corresponding buffers.
  const size_t nrow = static_cast<size_t>(dataset.extent(0));
  const size_t dim  = static_cast<size_t>(dataset.extent(1));

  constexpr size_t degree_on_device = static_cast<size_t>(detail::DEGREE_ON_DEVICE);
  constexpr size_t num_samples      = static_cast<size_t>(detail::NUM_SAMPLES);

  // Device working set (independent of the requested graph_degree; the on-device
  // list width is fixed to DEGREE_ON_DEVICE).
  size_t dev = 0;
  dev += nrow * dim * sizeof(__half);              // d_data_ (dataset cast to fp16)
  dev += nrow * sizeof(float);                     // l2_norms_ (L2/Cosine metrics)
  dev += nrow * degree_on_device * sizeof(int);    // graph_buffer_ (ID_t)
  dev += nrow * degree_on_device * sizeof(float);  // dists_buffer_ (also reused as d_rev_graph)
  dev += nrow * sizeof(int);                       // d_locks_
  dev += 2 * nrow * sizeof(int2);                  // d_list_sizes_new_ / _old_

  // Host working set. The GNND solver keeps a pageable distance matrix sized to
  // the (aligned) output degree plus a number of pinned staging buffers whose
  // width is fixed to DEGREE_ON_DEVICE / NUM_SAMPLES. The caller-owned output
  // graph (nrow * graph_degree) is intentionally excluded here.
  const size_t node_degree = detail::roundUp32(graph_degree);
  size_t host              = 0;
  host += nrow * node_degree * sizeof(float);       // GnndGraph::h_dists
  host += nrow * degree_on_device * sizeof(int);    // graph_host_buffer_
  host += nrow * degree_on_device * sizeof(float);  // dists_host_buffer_
  host += 2 * nrow * num_samples * idx_size;        // h_graph_new / h_graph_old
  host += 2 * nrow * num_samples * idx_size;        // h_rev_graph_new_ / _old_
  host += 4 * nrow * sizeof(int2);                  // h/d list sizes (new + old)

  return std::make_pair(host, dev);
}

}  // namespace cuvs::neighbors::nn_descent

#pragma GCC visibility push(default)
#include <cuda_fp16.h>
#pragma GCC visibility pop

#include <neighbors/vamana.cuh>

#include <cuvs/neighbors/vamana.hpp>

#include <cstdint>

namespace cuvs::neighbors::vamana {

#define CUVS_INST_VAMANA_BUILD(T, IdxT)                                           \
  auto build(raft::resources const& handle,                                       \
             const cuvs::neighbors::vamana::index_params& params,                 \
             raft::device_matrix_view<const T, int64_t, raft::row_major> dataset) \
    -> cuvs::neighbors::vamana::index<T, IdxT>                                    \
  {                                                                               \
    return cuvs::neighbors::vamana::build<T, IdxT>(handle, params, dataset);      \
  }                                                                               \
  auto build(raft::resources const& handle,                                       \
             const cuvs::neighbors::vamana::index_params& params,                 \
             raft::host_matrix_view<const T, int64_t, raft::row_major> dataset)   \
    -> cuvs::neighbors::vamana::index<T, IdxT>                                    \
  {                                                                               \
    return cuvs::neighbors::vamana::build<T, IdxT>(handle, params, dataset);      \
  }

CUVS_INST_VAMANA_BUILD(float, uint32_t);
CUVS_INST_VAMANA_BUILD(half, uint32_t);
CUVS_INST_VAMANA_BUILD(int8_t, uint32_t);
CUVS_INST_VAMANA_BUILD(uint8_t, uint32_t);

#undef CUVS_INST_VAMANA_BUILD

}  // namespace cuvs::neighbors::vamana
