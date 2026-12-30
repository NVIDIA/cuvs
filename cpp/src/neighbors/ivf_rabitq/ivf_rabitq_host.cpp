/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../../cluster/detail/kmeans_reduce_rows.cuh"
#include "../../core/detail/histogram_helpers.hpp"
#include "../../core/detail/shared_primitives.hpp"
#include "../../core/nvtx.hpp"
#include "../../core/omp_wrapper.hpp"
#include "../../util/serialize_validation.hpp"
#include "../detail/ann_utils.cuh"
#include "../detail/smem_utils.cuh"
#include "gpu_index/initializer_gpu.cuh"
#include "gpu_index/ivf_gpu.cuh"
#include "gpu_index/quantizer_gpu.cuh"
#include "gpu_index/rotator_gpu.cuh"
#include "gpu_index/searcher_gpu.cuh"
#include "jit_lto_kernels/kernel_def.hpp"
#include "jit_lto_kernels/kernel_params.cuh"
#include "jit_lto_kernels/launcher_factory.hpp"
#include "utils/memory.hpp"
#include "utils/reductions.cuh"
#include "utils/searcher_gpu_utils.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <cuda/memory_resource>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cuvs/cluster/kmeans.hpp>
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <cuvs/selection/select_k.hpp>
#include <cuvs/util/file_io.hpp>
#include <limits>
#include <mutex>
#include <numeric>
#include <queue>
#include <raft/core/copy.cuh>
#include <raft/core/cublas_macros.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cusolver_dn_handle.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/core/resources.hpp>
#include <raft/linalg/detail/cublaslt_wrappers.hpp>
#include <raft/linalg/detail/cusolver_wrappers.hpp>
#include <raft/linalg/gemm.cuh>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/cudart_utils.hpp>
#include <raft/util/integer_utils.hpp>
#include <random>
#include <rmm/device_buffer.hpp>
#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <thread>
#include <unordered_map>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq::detail {

FlatInitializerGPU::FlatInitializerGPU(raft::resources const& handle, size_t d, size_t k)
  : InitializerGPU(handle, d, k),
    centroids_(raft::make_device_matrix<float, int64_t, raft::row_major>(handle_, K, D))
{
}

__host__ __device__ float* FlatInitializerGPU::GetCentroid(PID id) const
{
  return const_cast<float*>(centroids_.data_handle()) + id * D;
}

void FlatInitializerGPU::AddVectors(const float* cent)
{
  RAFT_EXPECTS(cent != nullptr, "FlatInitializerGPU::AddVectors: cent is null");
  raft::copy(centroids_.data_handle(), cent, data_elements(), stream_);
}

// Loads the centroids from a file.
// The centroids are read into a temporary host buffer and then copied to the
// device memory.
void FlatInitializerGPU::LoadCentroids(std::ifstream& input, const char* filename)
{
  // Allocate temporary host buffer for centroids.
  auto host_buf = raft::make_host_vector<float, int64_t>(K * D);
  // Read the raw data from the file.
  input.read(reinterpret_cast<char*>(host_buf.data_handle()), data_bytes());
  RAFT_EXPECTS(input && input.gcount() == static_cast<std::streamsize>(data_bytes()),
               "Failed to read centroids from file: %s",
               filename);
  // Copy the data from host to device.
  raft::copy(centroids_.data_handle(), host_buf.data_handle(), data_elements(), stream_);
  raft::resource::sync_stream(handle_);
}

// Saves the centroids directly from device memory.
void FlatInitializerGPU::SaveCentroids(cuvs::util::kvikio_ofstream& output,
                                       const char* filename) const
{
  raft::resource::sync_stream(handle_);
  output.write_device(centroids_.data_handle(), data_bytes());
  RAFT_EXPECTS(static_cast<bool>(output), "Failed to write centroids to file: %s", filename);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail

namespace cuvs::neighbors::ivf_rabitq::detail {

size_t RotatorGPU::size() const { return D; }

void RotatorGPU::load(raft::resources const& handle, std::ifstream& input)
{
  auto stream            = raft::resource::get_cuda_stream(handle);
  auto host_buf          = raft::make_host_vector<float, int64_t>(D * D);
  const auto matrix_size = static_cast<std::streamsize>(sizeof(float) * D * D);
  input.read(reinterpret_cast<char*>(host_buf.data_handle()), matrix_size);
  RAFT_EXPECTS(input.gcount() == matrix_size, "unexpected EOF reading rotator matrix");
  raft::copy(rotation_matrix_.data_handle(), host_buf.data_handle(), D * D, stream);
  raft::resource::sync_stream(handle);
}

void RotatorGPU::save(raft::resources const& handle, cuvs::util::kvikio_ofstream& output) const
{
  raft::resource::sync_stream(handle);
  output.write_device(rotation_matrix_.data_handle(), sizeof(float) * D * D);
  RAFT_EXPECTS(static_cast<bool>(output), "failed to write rotator matrix");
}

// Rotate the matrix A and store the result in RAND_A on the GPU.
// A and RAND_A are assumed to be stored in row-major order.
// A is of size N x D and P is of size D x D, so the result is N x D.
// This function uses cuBLAS to perform the matrix multiplication.
void RotatorGPU::rotate(raft::resources const& handle,
                        const float* d_A,
                        float* d_RAND_A,
                        size_t N) const
{
  // cuBLAS assumes column-major storage by default. Since our matrices are in row-major order,
  // we can perform the multiplication as:
  //   RAND_A^T = P^T * A^T
  // which is equivalent to RAND_A = A * P, if we interpret the data as row-major.
  // Note that in Cublas it is RAND_A^T in column major, which is what we want in row-major
  // Here, we use the RAFT wrapper for gemm.
  raft::linalg::gemm(
    handle,
    raft::make_device_matrix_view<float, int64_t, raft::col_major>(
      const_cast<float*>(rotation_matrix_.data_handle()), D, D),
    raft::make_device_matrix_view<float, int64_t, raft::col_major>(const_cast<float*>(d_A), D, N),
    raft::make_device_matrix_view<float, int64_t, raft::col_major>(d_RAND_A, D, N));
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail

namespace cuvs::neighbors::ivf_rabitq::detail {

cudaError_t launch_build_cluster_meta_raw(cudaStream_t stream,
                                          GPUClusterMetaData* d_cluster_meta,
                                          const unsigned long long* d_counts,
                                          const size_t* d_offsets,
                                          size_t num_centroids);
cudaError_t launch_scatter_pids_raw(cudaStream_t stream,
                                    PID* d_flat_pids,
                                    const PID* d_cluster_ids,
                                    size_t* d_atomic_counters,
                                    size_t num_vectors);
cudaError_t cub_exclusive_sum_ull_to_size_t_raw(void* temp_storage,
                                                size_t& temp_storage_bytes,
                                                const unsigned long long* d_in,
                                                size_t* d_out,
                                                size_t num_items,
                                                cudaStream_t stream);
cudaError_t launch_prepare_keys_values_raw(cudaStream_t stream,
                                           const int* d_raft_idx,
                                           uint32_t* d_cluster_keys,
                                           uint32_t* d_query_values,
                                           int batch_size,
                                           int nprobe);
cudaError_t launch_combine_to_pairs_raw(cudaStream_t stream,
                                        const uint32_t* d_sorted_clusters,
                                        const uint32_t* d_sorted_queries,
                                        ClusterQueryPair* d_sorted_pairs,
                                        int total_pairs);
cudaError_t launch_compute_query_factors_f32_raw(cudaStream_t stream,
                                                 const float* d_query,
                                                 float* d_G_k1xSumq,
                                                 float* d_G_kbxSumq,
                                                 size_t num_queries,
                                                 size_t D,
                                                 size_t ex_bits);
cudaError_t launch_ivf_rabitq_outer_add_f32_raw(
  cudaStream_t stream, const float* a, size_t len_a, const float* b, size_t len_b, float* c);
cudaError_t launch_clamp_min_zero_f32_raw(cudaStream_t stream, float* data, size_t n);
cudaError_t launch_cast_u32_to_i64_raw(cudaStream_t stream,
                                       const uint32_t* src,
                                       int64_t* dst,
                                       size_t n);

IVFGPU::IVFGPU(raft::resources const& handle, size_t n, size_t dim, size_t k, size_t bits_per_dim)
  : handle_(handle),
    num_vectors(n),
    num_dimensions(dim),
    num_padded_dim(raft::round_up_safe<size_t>(dim, 64)),
    num_centroids(k),
    ex_bits(bits_per_dim - 1),
    initializer(nullptr),
    DQ(std::make_unique<DataQuantizerGPU>(handle_, dim, bits_per_dim - 1)),
    Rota(std::make_unique<RotatorGPU>(handle_, dim))
{
}

void IVFGPU::AllocateDeviceMemory()
{
  this->initializer = std::make_unique<FlatInitializerGPU>(handle_, num_padded_dim, num_centroids);

  // Compute the sizes for each data array.
  size_t short_data_size = GetShortDataBytesSimple();
  size_t long_code_size  = GetLongCodeBytes();
  size_t ex_factor_size  = GetExFactorBytes();
  size_t pids_size       = GetPIDsBytes();

  // Allocate memory for the quantized arrays (SoA layout).
  short_data_ =
    raft::make_device_vector<uint32_t, int64_t>(handle_, short_data_size / sizeof(uint32_t));
  short_factors_batch_ = raft::make_device_vector<float, int64_t>(
    handle_, GetShortDataFactorBytesBatch() / sizeof(float));
  long_code_ =
    raft::make_device_vector<uint8_t, int64_t>(handle_, long_code_size / sizeof(uint8_t));
  ex_factor_ =
    raft::make_device_vector<ExFactor, int64_t>(handle_, ex_factor_size / sizeof(ExFactor));
  ids_ = raft::make_device_vector<PID, int64_t>(handle_, pids_size / sizeof(PID));

  // Allocate memory for the per-cluster metadata and centroids.
  cluster_meta_ = raft::make_device_vector<GPUClusterMeta, int64_t>(handle_, num_centroids);
}

void IVFGPU::AllocateHostMemory()
{
  // Compute the sizes for each data array.
  size_t short_data_size = GetShortDataBytesSimple();
  size_t long_code_size  = GetLongCodeBytes();
  size_t ex_factor_size  = GetExFactorBytes();
  size_t pids_size       = GetPIDsBytes();

  this->short_data_host_ =
    raft::make_host_vector<uint32_t, int64_t>(short_data_size / sizeof(uint32_t));
  this->long_code_host_ =
    raft::make_host_vector<uint8_t, int64_t>(long_code_size / sizeof(uint8_t));
  this->ex_factor_host_ =
    raft::make_host_vector<ExFactor, int64_t>(ex_factor_size / sizeof(ExFactor));
  this->ids_host_ = raft::make_host_vector<PID, int64_t>(pids_size / sizeof(PID));
}

void IVFGPU::load(const char* filename)
{
  std::ifstream input(filename, std::ios::binary);
  RAFT_EXPECTS(input.is_open(), "failed to open file: %s", filename);

  auto read_exact = [&](void* ptr, size_t n_bytes) {
    input.read(reinterpret_cast<char*>(ptr), n_bytes);
    RAFT_EXPECTS(input.gcount() == static_cast<std::streamsize>(n_bytes),
                 "unexpected EOF reading header from: %s",
                 filename);
  };

  // Load metadata.
  read_exact(&this->num_vectors, sizeof(size_t));
  read_exact(&this->num_dimensions, sizeof(size_t));
  // Compute padded dimension.
  this->num_padded_dim = raft::round_up_safe<size_t>(this->num_dimensions, 64);
  read_exact(&this->num_centroids, sizeof(size_t));
  read_exact(&this->ex_bits, sizeof(size_t));

  // Skip legacy batch_flag field for backward compatibility
  bool legacy_batch_flag;
  read_exact(&legacy_batch_flag, sizeof(bool));

  // Validate header fields to guard against malicious or corrupted files. With these bounds,
  // downstream `num_vectors * per_vector_bytes` products in AllocateDeviceMemory/the Get*Bytes
  // helpers cannot overflow size_t (per_vector_bytes is bounded by num_padded_dim).
  RAFT_EXPECTS(num_dimensions > 0, "ivf_rabitq::deserialize: num_dimensions=0 in: %s", filename);
  RAFT_EXPECTS(ex_bits < 9,
               "ivf_rabitq::deserialize: ex_bits=%zu out of valid range [0, 9) in: %s",
               ex_bits,
               filename);
  RAFT_EXPECTS(num_centroids > 0 && num_centroids <= cuvs::util::kMaxIvfNLists,
               "ivf_rabitq::deserialize: num_centroids=%zu out of valid range (0, %u] in: %s",
               num_centroids,
               cuvs::util::kMaxIvfNLists,
               filename);
  RAFT_EXPECTS(cuvs::util::is_mul_no_overflow(num_vectors, num_padded_dim),
               "ivf_rabitq::deserialize: num_vectors=%zu * num_padded_dim=%zu overflows size_t "
               "in: %s",
               num_vectors,
               num_padded_dim,
               filename);

  // Initialize quantizer and rotator (host objects that drive GPU routines).
  this->DQ = std::make_unique<DataQuantizerGPU>(handle_, num_dimensions, ex_bits);
  read_exact(this->DQ->get_query_scaling_factor(), sizeof(DataQuantizerGPU::FastQuantizeFactors));
  this->Rota = std::make_unique<RotatorGPU>(handle_, num_dimensions, /*init_random=*/false);
  // Load cluster sizes.
  std::vector<size_t> cluster_sizes(num_centroids, 0);
  read_exact(cluster_sizes.data(), sizeof(size_t) * num_centroids);
  RAFT_EXPECTS(
    std::accumulate(cluster_sizes.begin(), cluster_sizes.end(), size_t(0)) == num_vectors,
    "cluster sizes do not sum to num_vectors in: %s",
    filename);

  // Load rotator from file.
  this->rotator().load(handle_, input);
  // Allocate device memory based on the cluster sizes.
  AllocateDeviceMemory();
  // Load initializer data (e.g., centroids) from file.
  this->initializer->LoadCentroids(input, filename);
  compute_centroid_norms();
  // Read directly into host mirrors and queue async H2D copies behind a single sync.
  auto read_into_host_and_device = [&](void* d_ptr, void* h_ptr, size_t n_bytes) {
    auto before = input.tellg();
    input.read(reinterpret_cast<char*>(h_ptr), n_bytes);
    auto got = static_cast<size_t>(input.gcount());
    RAFT_EXPECTS(got == n_bytes,
                 "unexpected EOF: wanted %zu bytes at offset %ld, got %zu%s%s",
                 n_bytes,
                 static_cast<long>(before),
                 got,
                 input.eof() ? " (hit EOF)" : "",
                 input.bad() ? " (I/O error)" : "");
    raft::copy(static_cast<uint8_t*>(d_ptr), static_cast<const uint8_t*>(h_ptr), n_bytes, stream_);
  };

  this->max_cluster_length = *std::max_element(cluster_sizes.begin(), cluster_sizes.end());

  // New change: host copy of ivf.
  AllocateHostMemory();
  read_into_host_and_device(
    short_data_.data_handle(), short_data_host_.data_handle(), GetShortDataBytesSimple());
  std::vector<std::uint8_t> h_short_factors(GetShortDataFactorBytesBatch());
  {
    const size_t n_bytes = h_short_factors.size();
    input.read(reinterpret_cast<char*>(h_short_factors.data()), n_bytes);
    if (input.gcount() != static_cast<std::streamsize>(n_bytes))
      throw std::runtime_error("unexpected EOF");
    raft::copy(reinterpret_cast<uint8_t*>(short_factors_batch_.data_handle()),
               h_short_factors.data(),
               n_bytes,
               stream_);
  }
  read_into_host_and_device(
    long_code_.data_handle(), long_code_host_.data_handle(), GetLongCodeBytes());
  read_into_host_and_device(
    ex_factor_.data_handle(), ex_factor_host_.data_handle(), GetExFactorBytes());
  read_into_host_and_device(ids_.data_handle(), ids_host_.data_handle(), GetPIDsBytes());
  raft::resource::sync_stream(handle_);

  // Initialize cluster metadata (host side) based on the loaded cluster sizes.
  init_clusters(cluster_sizes);

  input.close();
}

void IVFGPU::compute_centroid_norms()
{
  centroid_norms_     = raft::make_device_vector<float, int64_t>(handle_, num_centroids);
  auto centroids_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
    initializer->GetCentroid(0), num_centroids, num_padded_dim);
  cuvs::core::detail::row_l2_norm(handle_,
                                  centroids_view.data_handle(),
                                  centroid_norms_.data_handle(),
                                  centroids_view.extent(0),
                                  centroids_view.extent(1),
                                  false);
}

void IVFGPU::init_clusters(const std::vector<size_t>& cluster_sizes)
{
  // Allocate a host vector to hold cluster metadata.
  cluster_meta_host_ = raft::make_host_vector<GPUClusterMeta, int64_t>(num_centroids);

  size_t added_vectors = 0;
  for (size_t i = 0; i < num_centroids; ++i) {
    size_t num            = cluster_sizes[i];
    cluster_meta_host_(i) = {num, added_vectors};
    added_vectors += num;
  }

  // Copy the host cluster metadata to device memory.
  // cluster_meta_ must have been allocated with size: num_centroids * sizeof(GPUClusterMeta)
  raft::copy(cluster_meta_.data_handle(), cluster_meta_host_.data_handle(), num_centroids, stream_);
  raft::resource::sync_stream(handle_);
}

// for debug use

// Extract i-th code (MSB-first packing) from a bitstream.
// ex_bits in [1..7]. bytes_len is the byte-length of the code stream.
static inline uint32_t extract_code_msb(const uint8_t* bytes,
                                        size_t bytes_len,
                                        size_t i,
                                        int ex_bits)
{
  const size_t bit_index = i * ex_bits;    // absolute bit index in stream
  const size_t byte_idx  = bit_index / 8;  // byte holding the MSB of this code
  const int bit_off      = bit_index % 8;  // 0 => starts at MSB of bytes[byte_idx]

  // Build a 16-bit big-endian window: [bytes[byte_idx] | bytes[byte_idx+1]]
  const uint32_t b0  = (byte_idx < bytes_len) ? bytes[byte_idx] : 0u;
  const uint32_t b1  = (byte_idx + 1 < bytes_len) ? bytes[byte_idx + 1] : 0u;
  const uint32_t val = (b0 << 8) | b1;

  // Align MSB-first window so that the ex_bits land in the LSBs.
  // Example: ex_bits=3, bit_off=0 -> take bits 15..13 -> shift by 13.
  const int shift = 16 - ex_bits - bit_off;
  return (val >> shift) & ((1u << ex_bits) - 1u);
}

void print_first_vector(uint8_t* ex_data_, float* ex_factors_, size_t dim, int ex_bits)
{
  // 1) Number of bytes for the bit-packed codes (ceil).
  const size_t code_bytes = (dim * ex_bits + 7) / 8;

  // If your format pads to 4-byte alignment before the floats, use this instead:
  // const size_t code_bytes_padded = (code_bytes + 3) & ~size_t(3);
  // and then read floats from ex_data_ + code_bytes_padded.
  const uint8_t* ex_code = reinterpret_cast<const uint8_t*>(ex_data_);

  // 2) Safely read the floats (avoid potential unaligned pointer UB).
  const float* f_exadd     = reinterpret_cast<const float*>(ex_factors_);
  const float* f_exrescale = reinterpret_cast<const float*>(ex_factors_ + 1);

  // 3) Print first 20 codes (MSB-first, left->right within each byte).
  std::cout << "ExCode (first 20 dims): ";
  const int to_print = static_cast<int>(std::min<size_t>(20, dim));
  for (int i = 0; i < to_print; ++i) {
    uint32_t code = extract_code_msb(ex_code, code_bytes, static_cast<size_t>(i), ex_bits);
    std::cout << code << (i + 1 == to_print ? '\n' : ' ');
  }

  std::cout << "F_exadd     = " << *f_exadd << "\n";
  std::cout << "F_exrescale = " << *f_exrescale << "\n";
}

void IVFGPU::save(const char* filename) const
{
  RAFT_EXPECTS(num_centroids > 0, "IVF index has not been constructed");

  cuvs::util::kvikio_ofstream output(filename);

  auto write_exact = [&](const void* ptr, size_t n_bytes) {
    output.write(reinterpret_cast<const char*>(ptr), n_bytes);
    RAFT_EXPECTS(static_cast<bool>(output), "write failed to: %s", filename);
  };

  // Save meta data.
  write_exact(&num_vectors, sizeof(size_t));
  write_exact(&num_dimensions, sizeof(size_t));
  write_exact(&num_centroids, sizeof(size_t));
  write_exact(&ex_bits, sizeof(size_t));
  // Write legacy batch_flag=true for backward compatibility
  bool legacy_batch_flag = true;
  write_exact(&legacy_batch_flag, sizeof(bool));
  write_exact(DQ->get_query_scaling_factor(), sizeof(DataQuantizerGPU::FastQuantizeFactors));

  // Save number of vectors of each cluster.
  std::vector<GPUClusterMeta> h_cluster_meta(num_centroids);
  raft::copy(h_cluster_meta.data(), cluster_meta_.data_handle(), num_centroids, stream_);
  std::vector<size_t> cluster_sizes(num_centroids);
  raft::resource::sync_stream(handle_);
  for (size_t i = 0; i < num_centroids; i++) {
    cluster_sizes[i] = h_cluster_meta[i].num;
  }
  write_exact(cluster_sizes.data(), sizeof(size_t) * num_centroids);

  // Save rotator.
  this->rotator().save(handle_, output);

  // Save initializer data.
  this->initializer->SaveCentroids(output, filename);

  // Compute sizes for device arrays.
  size_t short_data_size = GetShortDataBytesSimple();
  size_t long_code_size  = GetLongCodeBytes();
  size_t ex_factor_size  = GetExFactorBytes();
  size_t ids_size        = GetPIDsBytes();
  // for batch data
  size_t short_factors_size = GetShortDataFactorBytesBatch();

  raft::resource::sync_stream(handle_);

  // Write raw arrays to file.
  output.write_device(short_data_.data_handle(), short_data_size);
  output.write_device(short_factors_batch_.data_handle(), short_factors_size);
  output.write_device(long_code_.data_handle(), long_code_size);
  output.write_device(ex_factor_.data_handle(), ex_factor_size);
  output.write_device(ids_.data_handle(), ids_size);

  output.close();
}

// ============================================
// Modified construct function
// ============================================

void IVFGPU::construct_on_gpu(const float* device_data,
                              const float* device_centroids,
                              const PID* device_cluster_ids,
                              bool fast_quantize)
{
  DQ->fast_quantize_flag = fast_quantize;

  // pre-compute rescaling factors for search
  DQ->compute_query_scaling_factors(this->num_padded_dim);

  // compute rescaling factors for quantization if needed
  if (DQ->fast_quantize_flag) {
    if (ex_bits == 3) {
      DQ->set_quantize_scaling_factors(DQ->get_query_scaling_factor()->const_scaling_factor_4bit);
    } else if (ex_bits == 7) {
      DQ->set_quantize_scaling_factors(DQ->get_query_scaling_factor()->const_scaling_factor_8bit);
    } else {
      DQ->compute_quantize_scaling_factors();
    }
  }

  // -------------------------
  // 2. Validate cluster IDs on GPU
  // -------------------------

  // -------------------------
  // 9. Allocate device memory for IVF arrays
  // -------------------------
  std::vector<size_t> counts(num_centroids);  // counts is not used here
  AllocateDeviceMemory();

  // -------------------------
  // 3. Compute histogram (cluster sizes) on GPU using CUB
  // -------------------------

  using CounterT = unsigned long long;

  rmm::device_uvector<CounterT> d_histogram(num_centroids, stream_);
  cuvs::core::detail::histogram_even(stream_.get(),
                                     raft::resource::get_workspace_resource_ref(handle_),
                                     device_cluster_ids,
                                     d_histogram.data(),
                                     static_cast<int>(num_centroids),
                                     static_cast<int64_t>(num_vectors));
  size_t temp_storage_bytes = 0;

  // -------------------------
  // 4. Compute prefix sum (offsets) on GPU using CUB
  // -------------------------
  rmm::device_uvector<size_t> d_offsets(num_centroids + 1, stream_);

  temp_storage_bytes = 0;
  RAFT_CUDA_TRY(cub_exclusive_sum_ull_to_size_t_raw(nullptr,
                                                    temp_storage_bytes,
                                                    d_histogram.data(),
                                                    d_offsets.data(),
                                                    num_centroids,
                                                    stream_.get()));

  {
    rmm::device_buffer d_temp_storage(temp_storage_bytes, stream_);
    RAFT_CUDA_TRY(cub_exclusive_sum_ull_to_size_t_raw(d_temp_storage.data(),
                                                      temp_storage_bytes,
                                                      d_histogram.data(),
                                                      d_offsets.data(),
                                                      num_centroids,
                                                      stream_.get()));
  }

  // Set the last offset element
  raft::copy(d_offsets.data() + num_centroids, &num_vectors, 1, stream_);

  // -------------------------
  // 5. Build cluster metadata on GPU
  // -------------------------
  GPUClusterMeta* d_cluster_meta_temp = cluster_meta_.data_handle();

  RAFT_CUDA_TRY(launch_build_cluster_meta_raw(
    stream_.get(), d_cluster_meta_temp, d_histogram.data(), d_offsets.data(), num_centroids));

  // -------------------------
  // 6. Scatter PIDs to flat array on GPU
  // -------------------------
  PID* d_flat_pids = ids_.data_handle();

  // Create atomic counters initialized with offsets
  rmm::device_uvector<size_t> d_atomic_counters(num_centroids, stream_);
  raft::copy(d_atomic_counters.data(), d_offsets.data(), num_centroids, stream_);

  RAFT_CUDA_TRY(launch_scatter_pids_raw(
    stream_.get(), d_flat_pids, device_cluster_ids, d_atomic_counters.data(), num_vectors));

  // -------------------------
  // 7. Copy cluster metadata back to host
  // -------------------------
  std::vector<GPUClusterMeta> h_cluster_meta(num_centroids);
  raft::copy(h_cluster_meta.data(), d_cluster_meta_temp, num_centroids, stream_);
  raft::resource::sync_stream(handle_);

  // -------------------------
  // 10. Allocate and process rotated centroids
  // -------------------------
  rmm::device_uvector<float> d_rotated_centroids(num_centroids * num_padded_dim, stream_);

  // -------------------------
  // 10.5 get max cluster length and allocate temporary buffer for quantization
  // Do note that this update will disable the ability of quantization with multiple streams
  // -------------------------
  max_cluster_length = 0;
  for (const auto& meta : h_cluster_meta) {
    max_cluster_length = std::max(max_cluster_length, meta.num);
  }
  DQ->alloc_buffers(max_cluster_length);

  // Process clusters sequentially
  for (size_t i = 0; i < num_centroids; ++i) {
    const float* cur_centroid = device_centroids + i * num_dimensions;
    float* cur_rotated_c      = d_rotated_centroids.data() + i * num_padded_dim;
    GPUClusterMeta& cp        = h_cluster_meta[i];
    quantize_cluster(cp, device_data, cur_centroid, cur_rotated_c);
  }

  // Add rotated centroids
  initializer->AddVectors(d_rotated_centroids.data());
  compute_centroid_norms();

  raft::resource::sync_stream(handle_);
}

void IVFGPU::construct_on_gpu_streaming(const float* host_data,
                                        const float* device_centroids,
                                        const PID* device_cluster_ids,
                                        bool fast_quantize,
                                        size_t batch_size_vectors)
{
  DQ->fast_quantize_flag = fast_quantize;

  // pre-compute rescaling factors for search
  DQ->compute_query_scaling_factors(this->num_padded_dim);

  // compute rescaling factors for quantization if needed
  if (DQ->fast_quantize_flag) {
    if (ex_bits == 3) {
      DQ->set_quantize_scaling_factors(DQ->get_query_scaling_factor()->const_scaling_factor_4bit);
    } else if (ex_bits == 7) {
      DQ->set_quantize_scaling_factors(DQ->get_query_scaling_factor()->const_scaling_factor_8bit);
    } else {
      DQ->compute_quantize_scaling_factors();
    }
  }

  // -------------------------
  // 1. Use cluster IDs already on device
  // -------------------------

  // -------------------------
  // 2. Allocate device memory for IVF arrays
  // -------------------------
  AllocateDeviceMemory();

  // -------------------------
  // 3. Compute histogram (cluster sizes) on GPU using CUB
  // -------------------------

  using CounterT = unsigned long long;

  auto d_histogram = raft::make_device_vector<CounterT, int64_t>(handle_, num_centroids);
  cuvs::core::detail::histogram_even(stream_.get(),
                                     raft::resource::get_workspace_resource_ref(handle_),
                                     device_cluster_ids,
                                     d_histogram.data_handle(),
                                     static_cast<int>(num_centroids),
                                     static_cast<int64_t>(num_vectors));

  void* d_temp_storage      = nullptr;
  size_t temp_storage_bytes = 0;

  // -------------------------
  // 4. Compute prefix sum (offsets) on GPU using CUB
  // -------------------------
  auto d_offsets = raft::make_device_vector<size_t, int64_t>(handle_, num_centroids + 1);

  d_temp_storage     = nullptr;
  temp_storage_bytes = 0;
  RAFT_CUDA_TRY(cub_exclusive_sum_ull_to_size_t_raw(d_temp_storage,
                                                    temp_storage_bytes,
                                                    d_histogram.data_handle(),
                                                    d_offsets.data_handle(),
                                                    num_centroids,
                                                    stream_.get()));

  auto d_temp_storage_vec = raft::make_device_vector<uint8_t, int64_t>(handle_, temp_storage_bytes);
  d_temp_storage          = d_temp_storage_vec.data_handle();

  RAFT_CUDA_TRY(cub_exclusive_sum_ull_to_size_t_raw(d_temp_storage,
                                                    temp_storage_bytes,
                                                    d_histogram.data_handle(),
                                                    d_offsets.data_handle(),
                                                    num_centroids,
                                                    stream_.get()));

  // Set the last offset element
  raft::copy(d_offsets.data_handle() + num_centroids, &num_vectors, 1, stream_);

  // -------------------------
  // 5. Build cluster metadata on GPU
  // -------------------------
  GPUClusterMeta* d_cluster_meta_temp = cluster_meta_.data_handle();

  RAFT_CUDA_TRY(launch_build_cluster_meta_raw(stream_.get(),
                                              d_cluster_meta_temp,
                                              d_histogram.data_handle(),
                                              d_offsets.data_handle(),
                                              num_centroids));

  // -------------------------
  // 6. Scatter PIDs to flat array on GPU
  // -------------------------
  PID* d_flat_pids = ids_.data_handle();

  // Create atomic counters initialized with offsets
  auto d_atomic_counters = raft::make_device_vector<size_t, int64_t>(handle_, num_centroids);
  raft::copy(d_atomic_counters.data_handle(), d_offsets.data_handle(), num_centroids, stream_);

  RAFT_CUDA_TRY(launch_scatter_pids_raw(
    stream_.get(), d_flat_pids, device_cluster_ids, d_atomic_counters.data_handle(), num_vectors));

  // -------------------------
  // 7. Copy cluster metadata back to host for batching
  // -------------------------
  std::vector<GPUClusterMeta> h_cluster_meta(num_centroids);
  raft::copy(h_cluster_meta.data(), d_cluster_meta_temp, num_centroids, stream_);
  raft::resource::sync_stream(handle_);

  // -------------------------
  // 8. Compute max cluster length and allocate buffers
  // -------------------------
  max_cluster_length = 0;
  for (size_t i = 0; i < num_centroids; ++i) {
    max_cluster_length = std::max(max_cluster_length, h_cluster_meta[i].num);
  }
  RAFT_EXPECTS(max_cluster_length <= batch_size_vectors,
               "max cluster size (%zu) exceeds batch_size_vectors (%zu); "
               "increase batch_size_vectors so every cluster fits in one batch",
               max_cluster_length,
               batch_size_vectors);
  DQ->alloc_buffers(max_cluster_length);

  // -------------------------
  // 9. Allocate rotated centroids buffer
  // -------------------------
  auto d_rotated_centroids =
    raft::make_device_vector<float, int64_t>(handle_, num_centroids * num_padded_dim);

  // -------------------------
  // 10. Batch clusters and stream to GPU
  // -------------------------
  // Preallocate batch buffers (reused across all batch iterations)
  auto h_flat_pids = raft::make_host_vector<PID, int64_t>(num_vectors);
  if (num_vectors > 0) {
    raft::copy(h_flat_pids.data_handle(), d_flat_pids, num_vectors, stream_);
    raft::resource::sync_stream(handle_);
  }
  auto batch_data = raft::make_host_vector<float, int64_t>(batch_size_vectors * num_dimensions);
  auto d_batch_data =
    raft::make_device_vector<float, int64_t>(handle_, batch_size_vectors * num_dimensions);

  size_t batch_count     = 0;
  bool has_pending_batch = false;

  const size_t max_threads =
    static_cast<size_t>(std::max(1, std::min<int>(cuvs::core::omp::get_max_threads(), 32)));

  size_t cluster_idx = 0;

  while (cluster_idx < num_centroids) {
    batch_count++;
    // Determine batch: complete clusters only
    size_t batch_start_cluster = cluster_idx;
    size_t batch_vectors       = 0;
    size_t batch_start_offset  = h_cluster_meta[cluster_idx].start_index;

    while (cluster_idx < num_centroids &&
           batch_vectors + h_cluster_meta[cluster_idx].num <= batch_size_vectors) {
      batch_vectors += h_cluster_meta[cluster_idx].num;
      cluster_idx++;
    }

    // Every cluster fits into a batch (checked above), so each batch makes progress.
    RAFT_EXPECTS(cluster_idx > batch_start_cluster, "IVF-RaBitQ streaming batch is empty");

    // -------------------------
    // 11. Gather and transfer batch data to GPU using reordered PIDs
    // -------------------------

    // A batch that only contains empty clusters has no data to transfer, but the clusters still
    // need their rotated centroids below.
    if (batch_vectors > 0) {
      // Wait for prior batch H2D copy to finish reading batch_data before refilling it.
      if (has_pending_batch) { raft::resource::sync_stream(handle_); }

      constexpr size_t kMinBytesPerThread = size_t{1} << 20;
      const size_t total_bytes            = batch_vectors * num_dimensions * sizeof(float);
      size_t n_threads                    = 1;
      if (max_threads > 1 && total_bytes >= kMinBytesPerThread) {
        size_t desired = std::min(max_threads, total_bytes / kMinBytesPerThread);
        while (n_threads * 2 <= desired) {
          n_threads *= 2;
        }
      }

      const PID* batch_pids_ptr = h_flat_pids.data_handle() + batch_start_offset;
#pragma omp parallel if (n_threads > 1) num_threads(n_threads)
      {
        size_t tid = (n_threads > 1) ? static_cast<size_t>(cuvs::core::omp::get_thread_num()) : 0;
        size_t chunk_size = batch_vectors / n_threads;
        size_t start      = tid * chunk_size;
        size_t end        = (tid == n_threads - 1) ? batch_vectors : start + chunk_size;

        for (size_t i = start; i < end; ++i) {
          std::memcpy(&batch_data.data_handle()[i * num_dimensions],
                      &host_data[batch_pids_ptr[i] * num_dimensions],
                      num_dimensions * sizeof(float));
        }
      }

      // Transfer batch to GPU (reuse preallocated buffer)
      raft::copy(d_batch_data.data_handle(),
                 batch_data.data_handle(),
                 batch_vectors * num_dimensions,
                 stream_);
      has_pending_batch = true;
    }

    // -------------------------
    // 12. Quantize each cluster in the batch
    // -------------------------

    size_t batch_offset = 0;
    for (size_t c = batch_start_cluster; c < cluster_idx; ++c) {
      // Empty clusters are quantized too, so that their rotated centroids are initialized.
      size_t cluster_size = h_cluster_meta[c].num;

      const float* cur_centroid = device_centroids + c * num_dimensions;
      float* cur_rotated_c      = d_rotated_centroids.data_handle() + c * num_padded_dim;
      GPUClusterMeta& cp        = h_cluster_meta[c];

      // Quantize this cluster's data (contiguous in batch, SoA layout)
      const float* cluster_data = d_batch_data.data_handle() + batch_offset * num_dimensions;

      // Quantize using batch-optimized path
      DQ->quantize_batch_opt_contiguous(cluster_data,
                                        cur_centroid,
                                        cluster_size,
                                        this->rotator(),
                                        cp.first_block(*this),
                                        cp.short_factor_batch(*this, 0),
                                        cp.long_code(*this, 0, DQ->long_code_length()),
                                        reinterpret_cast<float*>(cp.ex_factor(*this, 0)),
                                        cur_rotated_c);

      batch_offset += cluster_size;
    }
  }

  // -------------------------
  // 13. Add rotated centroids
  // -------------------------
  initializer->AddVectors(d_rotated_centroids.data_handle());
  compute_centroid_norms();

  raft::resource::sync_stream(handle_);
}

void IVFGPU::quantize_cluster(GPUClusterMeta& cp,
                              const float* d_data,      // device pointer
                              const float* d_centroid,  // device pointer
                              float* d_rotated_c) const
{  // device pointer for rotated centroid
  size_t num = cp.num;
  // Copy the IDs for this cluster into device memory.
  // Note: cp.ids(this) returns ids_ + cp.start_index.
  const PID* idp = cp.ids(*this);

  // Call the GPU quantization function (SoA layout).
  DQ->quantize_batch_opt(d_data,
                         d_centroid,
                         idp,
                         num,
                         this->rotator(),
                         cp.first_block(*this),
                         cp.short_factor_batch(*this, 0),
                         cp.long_code(*this, 0, DQ->long_code_length()),
                         reinterpret_cast<float*>(cp.ex_factor(*this, 0)),
                         d_rotated_c);
}

void sort_cluster_query_pairs(raft::resources const& handle,
                              int* d_raft_idx,
                              ClusterQueryPair* d_sorted_pairs,
                              int batch_size,
                              int nprobe)
{
  cudaStream_t stream   = raft::resource::get_cuda_stream(handle).get();
  const int total_pairs = batch_size * nprobe;
  if (total_pairs <= 0) { return; }

  auto d_cluster_keys    = raft::make_device_vector<uint32_t, int64_t>(handle, total_pairs);
  auto d_query_values    = raft::make_device_vector<uint32_t, int64_t>(handle, total_pairs);
  auto d_sorted_clusters = raft::make_device_vector<uint32_t, int64_t>(handle, total_pairs);
  auto d_sorted_queries  = raft::make_device_vector<uint32_t, int64_t>(handle, total_pairs);

  RAFT_CUDA_TRY(launch_prepare_keys_values_raw(stream,
                                               d_raft_idx,
                                               d_cluster_keys.data_handle(),
                                               d_query_values.data_handle(),
                                               batch_size,
                                               nprobe));

  cub::DoubleBuffer<uint32_t> d_keys(d_cluster_keys.data_handle(), d_sorted_clusters.data_handle());
  cub::DoubleBuffer<uint32_t> d_vals(d_query_values.data_handle(), d_sorted_queries.data_handle());
  constexpr int kEndBit     = static_cast<int>(sizeof(uint32_t) * 8);
  size_t temp_storage_bytes = 0;
  cuvs::cluster::kmeans::detail::radix_sort_pairs_u32(
    nullptr, temp_storage_bytes, d_keys, d_vals, total_pairs, kEndBit, stream);
  rmm::device_buffer d_temp_storage(temp_storage_bytes, stream);
  cuvs::cluster::kmeans::detail::radix_sort_pairs_u32(
    d_temp_storage.data(), temp_storage_bytes, d_keys, d_vals, total_pairs, kEndBit, stream);

  RAFT_CUDA_TRY(launch_combine_to_pairs_raw(
    stream, d_keys.Current(), d_vals.Current(), d_sorted_pairs, total_pairs));
}

template <typename T>
void computeQueryFactors(raft::device_matrix_view<const T, int64_t, raft::row_major> queries,
                         raft::device_vector_view<float, int64_t> d_G_k1xSumq,
                         raft::device_vector_view<float, int64_t> d_G_kbxSumq,
                         size_t ex_bits,
                         cudaStream_t stream)
{
  static_assert(std::is_same_v<T, float>, "computeQueryFactors only supports float");
  RAFT_CUDA_TRY(launch_compute_query_factors_f32_raw(stream,
                                                     queries.data_handle(),
                                                     d_G_k1xSumq.data_handle(),
                                                     d_G_kbxSumq.data_handle(),
                                                     static_cast<size_t>(queries.extent(0)),
                                                     static_cast<size_t>(queries.extent(1)),
                                                     ex_bits));
}

// normal way to first sort (cluster, query) pairs, then use a CTA to do the search
void IVFGPU::PrepareClusterSearchInputs(
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  size_t nprobe,
  SearcherGPU& searcher,
  raft::device_vector<ClusterQueryPair, int64_t>& d_sorted_pairs,
  raft::device_vector<float, int64_t>& d_G_k1xSumq,
  raft::device_vector<float, int64_t>& d_G_kbxSumq)
{
  raft::resources const& searcher_handle = searcher.get_handle();
  cuda::stream_ref searcher_stream       = searcher.get_stream();
  const size_t batch_size                = queries.extent(0);

  // Compute ||q - c||^2 = -2 * q . c + ||q||^2 + ||c||^2 into centroid_distances:
  //  (1) query norms (squared L2, no sqrt - default fin_op on L2Norm returns sum of squares;
  //      centroid norms were precomputed in compute_centroid_norms() and cached in centroid_norms_)
  //  (2) outer_add writes (q_norm + c_norm) into centroid_distances, overwriting the prior
  //      uninitialized contents of the freshly-allocated SearcherGPU scratch buffer
  //  (3) matmul with beta=1 accumulates -2 * Q * C^T on top
  cuvs::core::detail::row_l2_norm(searcher_handle,
                                  queries.data_handle(),
                                  searcher.get_q_norms(),
                                  queries.extent(0),
                                  queries.extent(1),
                                  false);
  RAFT_CUDA_TRY(launch_ivf_rabitq_outer_add_f32_raw(searcher_stream.get(),
                                                    searcher.get_q_norms(),
                                                    batch_size,
                                                    centroid_norms_.data_handle(),
                                                    num_centroids,
                                                    searcher.get_centroid_distances()));
  const float alpha = -2.f, beta = 1.f;
  raft::linalg::detail::matmul</* DevicePointerMode = */ false>(searcher_handle,
                                                                /* trans_a = */ true,
                                                                /* trans_b = */ false,
                                                                num_centroids,
                                                                batch_size,
                                                                num_padded_dim,
                                                                &alpha,
                                                                initializer->GetCentroid(0),
                                                                num_padded_dim,
                                                                queries.data_handle(),
                                                                num_padded_dim,
                                                                &beta,
                                                                searcher.get_centroid_distances(),
                                                                num_centroids);
  // Rounding in the expanded form can make ||q - c||^2 slightly negative when the query is on (or
  // very near) a centroid. The search kernels take sqrt(||q - c||^2) for the error bound, which is
  // NaN for a negative value, and a NaN lower bound drops every vector of that list, so clamp to 0.
  RAFT_CUDA_TRY(launch_clamp_min_zero_f32_raw(
    searcher_stream.get(), searcher.get_centroid_distances(), batch_size * num_centroids));

  // Step 4: select top-nprobe clusters per query
  auto d_raft_vals = raft::make_device_matrix<float, int64_t>(searcher_handle, batch_size, nprobe);
  auto d_raft_idx  = raft::make_device_matrix<int, int64_t>(searcher_handle, batch_size, nprobe);
  auto in_view     = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
    searcher.get_centroid_distances(), batch_size, num_centroids);
  cuvs::selection::select_k(searcher_handle,
                            in_view,
                            std::nullopt,
                            d_raft_vals.view(),
                            d_raft_idx.view(),
                            /*select_min=*/true,
                            /*sorted=*/true);

  // Step 5: sort (cluster, query) pairs
  d_sorted_pairs =
    raft::make_device_vector<ClusterQueryPair, int64_t>(searcher_handle, batch_size * nprobe);
  sort_cluster_query_pairs(
    searcher_handle, d_raft_idx.data_handle(), d_sorted_pairs.data_handle(), batch_size, nprobe);

  // Step 6: compute query factors (stream-ordered with SearcherGPU on the same stream)
  d_G_k1xSumq = raft::make_device_vector<float, int64_t>(searcher_handle, batch_size);
  d_G_kbxSumq = raft::make_device_vector<float, int64_t>(searcher_handle, batch_size);
  computeQueryFactors<float>(
    queries, d_G_k1xSumq.view(), d_G_kbxSumq.view(), ex_bits, searcher_stream.get());
}

void IVFGPU::BatchClusterSearch(
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  size_t k,
  size_t nprobe,
  SearcherGPU& searcher,
  size_t batch_size,
  raft::device_matrix_view<float, int64_t, raft::row_major> d_final_dists,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> d_final_pids)
{
  auto d_sorted_pairs =
    raft::make_device_vector<ClusterQueryPair, int64_t>(searcher.get_handle(), 0);
  auto d_G_k1xSumq = raft::make_device_vector<float, int64_t>(searcher.get_handle(), 0);
  auto d_G_kbxSumq = raft::make_device_vector<float, int64_t>(searcher.get_handle(), 0);
  PrepareClusterSearchInputs(queries, nprobe, searcher, d_sorted_pairs, d_G_k1xSumq, d_G_kbxSumq);
  searcher.SearchClusterQueryPairs(*this,
                                   cluster_meta_.data_handle(),
                                   d_sorted_pairs.data_handle(),
                                   batch_size,
                                   queries,
                                   d_G_k1xSumq.data_handle(),
                                   d_G_kbxSumq.data_handle(),
                                   nprobe,
                                   k,
                                   d_final_dists,
                                   d_final_pids);
}

void IVFGPU::BatchClusterSearchLUT16(
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  size_t k,
  size_t nprobe,
  SearcherGPU& searcher,
  size_t batch_size,
  raft::device_matrix_view<float, int64_t, raft::row_major> d_final_dists,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> d_final_pids)
{
  auto d_sorted_pairs =
    raft::make_device_vector<ClusterQueryPair, int64_t>(searcher.get_handle(), 0);
  auto d_G_k1xSumq = raft::make_device_vector<float, int64_t>(searcher.get_handle(), 0);
  auto d_G_kbxSumq = raft::make_device_vector<float, int64_t>(searcher.get_handle(), 0);
  PrepareClusterSearchInputs(queries, nprobe, searcher, d_sorted_pairs, d_G_k1xSumq, d_G_kbxSumq);
  searcher.SearchClusterQueryPairsSharedMemOpt(*this,
                                               cluster_meta_.data_handle(),
                                               d_sorted_pairs.data_handle(),
                                               batch_size,
                                               queries,
                                               d_G_k1xSumq.data_handle(),
                                               d_G_kbxSumq.data_handle(),
                                               nprobe,
                                               k,
                                               d_final_dists,
                                               d_final_pids);
}

void IVFGPU::BatchClusterSearchQuantizeQuery(
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  size_t k,
  size_t nprobe,
  SearcherGPU& searcher,
  size_t batch_size,
  raft::device_matrix_view<float, int64_t, raft::row_major> d_final_dists,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> d_final_pids,
  int query_bits)
{
  auto d_sorted_pairs =
    raft::make_device_vector<ClusterQueryPair, int64_t>(searcher.get_handle(), 0);
  auto d_G_k1xSumq = raft::make_device_vector<float, int64_t>(searcher.get_handle(), 0);
  auto d_G_kbxSumq = raft::make_device_vector<float, int64_t>(searcher.get_handle(), 0);
  PrepareClusterSearchInputs(queries, nprobe, searcher, d_sorted_pairs, d_G_k1xSumq, d_G_kbxSumq);
  searcher.SearchClusterQueryPairsQuantizeQuery(*this,
                                                cluster_meta_.data_handle(),
                                                d_sorted_pairs.data_handle(),
                                                batch_size,
                                                queries,
                                                d_G_k1xSumq.data_handle(),
                                                d_G_kbxSumq.data_handle(),
                                                nprobe,
                                                k,
                                                d_final_dists,
                                                d_final_pids,
                                                query_bits == 4);
}

void cast_u32_to_i64(cuda::stream_ref stream, const uint32_t* src, int64_t* dst, size_t n)
{
  RAFT_CUDA_TRY(launch_cast_u32_to_i64_raw(stream.get(), src, dst, n));
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail

namespace cuvs::neighbors::ivf_rabitq::detail {

// Internal zero-RAFT kernel launchers (ivf_rabitq_kernels.cu, ivf_rabitq_quantizer_kernels.cu).
cudaError_t launch_rabitq_fill_normal_f32_raw(cudaStream_t stream,
                                              float* dst,
                                              size_t n,
                                              uint64_t seed);
cudaError_t launch_gather_and_pad_raw(cudaStream_t stream,
                                      const float* d_data,
                                      const PID* d_IDs,
                                      const float* d_centroid,
                                      float* d_X_and_C_pad,
                                      size_t num_points,
                                      size_t DIM,
                                      size_t D);
cudaError_t launch_subtract_normalize_binarize_raw(cudaStream_t stream,
                                                   const float* d_XP,
                                                   const float* d_CP,
                                                   float* d_XP_residuals,
                                                   float* d_XP_norm,
                                                   int* d_bin_XP,
                                                   size_t num_points,
                                                   size_t D);
cudaError_t launch_pack_and_compute_factors_raw(cudaStream_t stream,
                                                const float* d_centroid,
                                                const int* d_bin_XP,
                                                const float* d_XP,
                                                float kConstEpsilon,
                                                size_t N,
                                                size_t D,
                                                float* d_factors,
                                                uint32_t* d_packed_code);
cudaError_t launch_exrabitq_fused_batch_raw(cudaStream_t stream,
                                            bool use_fast,
                                            const int* d_bin_XP,
                                            const float* d_XP_norm,
                                            const float* d_XP,
                                            const float* d_centroid,
                                            size_t num_points,
                                            size_t D,
                                            size_t EX_BITS,
                                            float const_scaling_factor,
                                            uint8_t* d_long_code,
                                            float* d_ex_factor);
cudaError_t launch_fully_fused_rescale_raw(cudaStream_t stream,
                                           int block_size,
                                           size_t smem,
                                           float* d_factors,
                                           int rows,
                                           int cols,
                                           int ex_bits,
                                           unsigned long long seed);

RotatorGPU::RotatorGPU(raft::resources const& handle, uint32_t dim, bool init_random)
  : D(raft::round_up_safe<uint32_t>(dim, 64u)),
    rotation_matrix_(raft::make_device_matrix<float, int64_t, raft::row_major>(handle, D, D))
{
  if (!init_random) { return; }
  auto stream     = raft::resource::get_cuda_stream(handle);
  cudaStream_t cs = stream.get();
  float* mat      = rotation_matrix_.data_handle();
  RAFT_CUDA_TRY(launch_rabitq_fill_normal_f32_raw(cs, mat, static_cast<size_t>(D) * D, 7ULL));

  auto cusolver   = raft::resource::get_cusolver_dn_handle(handle);
  auto is_dry_run = raft::resource::get_dry_run_flag(handle);
  const int n     = static_cast<int>(D);
  rmm::device_uvector<float> tau(D, stream);
  if (!is_dry_run) { RAFT_CUDA_TRY(cudaMemsetAsync(tau.data(), 0, sizeof(float) * D, cs)); }
  rmm::device_scalar<int> dev_info(stream);
  int ws_geqrf = 0;
  int ws_orgqr = 0;
  RAFT_CUSOLVER_TRY(
    raft::linalg::detail::cusolverDngeqrf_bufferSize(cusolver, n, n, mat, n, &ws_geqrf));
  RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnorgqr_bufferSize(
    cusolver, n, n, n, mat, n, tau.data(), &ws_orgqr));
  rmm::device_uvector<float> workspace(std::max(ws_geqrf, ws_orgqr), stream);
  if (!is_dry_run) {
    RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDngeqrf(
      cusolver, n, n, mat, n, tau.data(), workspace.data(), ws_geqrf, dev_info.data(), cs));
    RAFT_CUSOLVER_TRY(raft::linalg::detail::cusolverDnorgqr(
      cusolver, n, n, n, mat, n, tau.data(), workspace.data(), ws_orgqr, dev_info.data(), cs));
  }
}

namespace {

void data_transformation_batch_opt(const float* d_data,
                                   const float* d_centroid,
                                   const PID* d_IDs,
                                   size_t num_points,
                                   const RotatorGPU& rotator,
                                   float* d_rotated_c,
                                   float* d_XP_norm,
                                   int* d_bin_XP,
                                   float* d_XP_output,
                                   float* d_X_and_C_pad,
                                   size_t DIM,
                                   size_t D,
                                   raft::resources const& handle);
void data_transformation_batch_opt_contiguous(const float* d_contiguous_data,
                                              const float* d_centroid,
                                              size_t num_points,
                                              const RotatorGPU& rotator,
                                              float* d_rotated_c,
                                              float* d_XP_norm,
                                              int* d_bin_XP,
                                              float* d_XP_output,
                                              float* d_X_and_C_pad,
                                              size_t DIM,
                                              size_t D,
                                              raft::resources const& handle);
void rabitq_codes_and_factors_fused(const float* d_rotated_c,
                                    const int* d_bin_XP,
                                    const float* d_XP,
                                    uint32_t* d_short_data,
                                    float* d_short_data_factors,
                                    size_t num_points,
                                    size_t D,
                                    raft::resources const& handle);
void exrabitq_codes_and_factors_fused(const int* d_bin_XP,
                                      const float* d_XP_norm,
                                      float* d_XP,
                                      uint8_t* d_long_code,
                                      float* d_ex_factor,
                                      const float* d_centroid,
                                      size_t num_points,
                                      size_t D,
                                      size_t EX_BITS,
                                      float const_scaling_factor,
                                      raft::resources const& handle);
void exrabitq_codes_and_factors_fused_ori(const int* d_bin_XP,
                                          const float* d_XP_norm,
                                          float* d_XP,
                                          uint8_t* d_long_code,
                                          float* d_ex_factor,
                                          const float* d_centroid,
                                          size_t num_points,
                                          size_t D,
                                          size_t EX_BITS,
                                          raft::resources const& handle);

void data_transformation_batch_opt(const float* d_data,
                                   const float* d_centroid,
                                   const PID* d_IDs,
                                   size_t num_points,
                                   const RotatorGPU& rotator,
                                   float* d_rotated_c,
                                   float* d_XP_norm,
                                   int* d_bin_XP,
                                   float* d_XP_output,
                                   float* d_X_and_C_pad,
                                   size_t DIM,
                                   size_t D,
                                   raft::resources const& handle)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  // 1. Allocate a single temporary buffer for both padded data and the padded centroid.

  // 2. Launch a single kernel to gather and pad both data and centroid.
  RAFT_CUDA_TRY(launch_gather_and_pad_raw(
    stream.get(), d_data, d_IDs, d_centroid, d_X_and_C_pad, num_points, DIM, D));

  // 3. Allocate a single output buffer for both rotated data (XP) and rotated centroid (CP).
  float* d_XP_and_CP = d_XP_output;

  // 4. Perform a single, combined rotation.
  // The input is d_X_and_C_pad, output is d_XP_and_CP. The number of "points" is num_points + 1.
  rotator.rotate(handle, d_X_and_C_pad, d_XP_and_CP, num_points + 1);

  // Create pointers to the specific results within the combined buffer.
  float* d_XP = d_XP_and_CP;
  float* d_CP = d_XP_and_CP + num_points * D;

  // 5. Save the rotated centroid: copy CP into d_rotated_c.
  raft::copy(d_rotated_c, d_CP, D, stream);

  // An empty list only needs its rotated centroid; a launch with zero blocks is invalid.
  if (num_points == 0) { return; }

  // 6. Launch the single FUSED kernel for subtract, normalize, and binarize.
  RAFT_CUDA_TRY(launch_subtract_normalize_binarize_raw(
    stream.get(), d_XP, d_CP, d_XP_output, d_XP_norm, d_bin_XP, num_points, D));
}

// Fused function to compute RaBitQ codes and factors in a single pass.
void rabitq_codes_and_factors_fused(const float* d_rotated_c,
                                    const int* d_bin_XP,
                                    const float* d_XP,
                                    uint32_t* d_short_data,
                                    float* d_short_data_factors,
                                    size_t num_points,
                                    size_t D,
                                    raft::resources const& handle)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  RAFT_CUDA_TRY(launch_pack_and_compute_factors_raw(stream.get(),
                                                    d_rotated_c,
                                                    d_bin_XP,
                                                    d_XP,
                                                    1.9f,
                                                    num_points,
                                                    D,
                                                    d_short_data_factors,
                                                    d_short_data));
}

//---------------------------------------------------------------------------
// Host function: exrabitq_codes_batch (Optimized)
// Launches a single fused kernel to compute ExRaBitQ codes and factors.
void exrabitq_codes_and_factors_fused(const int* d_bin_XP,
                                      const float* d_XP_norm,
                                      float* d_XP,
                                      uint8_t* d_long_code,
                                      float* d_ex_factor,
                                      const float* d_centroid,
                                      size_t num_points,
                                      size_t D,
                                      size_t EX_BITS,
                                      float const_scaling_factor,
                                      raft::resources const& handle)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  RAFT_CUDA_TRY(launch_exrabitq_fused_batch_raw(stream.get(),
                                                true,
                                                d_bin_XP,
                                                d_XP_norm,
                                                d_XP,
                                                d_centroid,
                                                num_points,
                                                D,
                                                EX_BITS,
                                                const_scaling_factor,
                                                d_long_code,
                                                d_ex_factor));
}

}  // anonymous namespace

void DataQuantizerGPU::quantize_batch_opt(const float* d_data,
                                          const float* d_centroid,
                                          const PID* d_IDs,
                                          size_t num_points,
                                          const RotatorGPU& rotator,
                                          uint32_t* d_short_data,
                                          float* d_short_data_factors,
                                          uint8_t* d_long_code,
                                          float* d_ex_factor,
                                          float* d_rotated_c)
{
  // 1. Data Transformation:
  data_transformation_batch_opt(d_data,
                                d_centroid,
                                d_IDs,
                                num_points,
                                rotator,
                                d_rotated_c,
                                d_XP_norm.data_handle(),
                                d_bin_XP.data_handle(),
                                d_XP.data_handle(),
                                d_X_and_C_pad.data_handle(),
                                DIM,
                                D,
                                handle_);

  // An empty list has no codes or factors to compute.
  if (num_points == 0) { return; }

  rabitq_codes_and_factors_fused(d_rotated_c,
                                 d_bin_XP.data_handle(),
                                 d_XP.data_handle(),
                                 d_short_data,
                                 d_short_data_factors,
                                 num_points,
                                 D,
                                 handle_);

  // 5. Compute ExRaBitQ quantization codes.
  if (fast_quantize_flag) {
    exrabitq_codes_and_factors_fused(d_bin_XP.data_handle(),
                                     d_XP_norm.data_handle(),
                                     d_XP.data_handle(),
                                     d_long_code,
                                     d_ex_factor,
                                     d_rotated_c,
                                     num_points,
                                     D,
                                     EX_BITS,
                                     const_scaling_factor,
                                     handle_);
  } else {
    exrabitq_codes_and_factors_fused_ori(d_bin_XP.data_handle(),
                                         d_XP_norm.data_handle(),
                                         d_XP.data_handle(),
                                         d_long_code,
                                         d_ex_factor,
                                         d_rotated_c,
                                         num_points,
                                         D,
                                         EX_BITS,
                                         handle_);
  }
}

namespace {

void data_transformation_batch_opt_contiguous(const float* d_contiguous_data,
                                              const float* d_centroid,
                                              size_t num_points,
                                              const RotatorGPU& rotator,
                                              float* d_rotated_c,
                                              float* d_XP_norm,
                                              int* d_bin_XP,
                                              float* d_XP_output,
                                              float* d_X_and_C_pad,
                                              size_t DIM,
                                              size_t D,
                                              raft::resources const& handle)
{
  auto stream = raft::resource::get_cuda_stream(handle);

  // 1. Allocate a single temporary buffer for both padded data and the padded centroid.

  // 2. Launch a single kernel to copy, pad, and add centroid.
  RAFT_CUDA_TRY(launch_gather_and_pad_raw(
    stream.get(), d_contiguous_data, nullptr, d_centroid, d_X_and_C_pad, num_points, DIM, D));

  // 3. Allocate a single output buffer for both rotated data (XP) and rotated centroid (CP).
  float* d_XP_and_CP = d_XP_output;

  // 4. Perform a single, combined rotation.
  // The input is d_X_and_C_pad, output is d_XP_and_CP. The number of "points" is num_points + 1.
  rotator.rotate(handle, d_X_and_C_pad, d_XP_and_CP, num_points + 1);

  // Create pointers to the specific results within the combined buffer.
  float* d_XP = d_XP_and_CP;
  float* d_CP = d_XP_and_CP + num_points * D;

  // 5. Save the rotated centroid: copy CP into d_rotated_c.
  raft::copy(d_rotated_c, d_CP, D, stream);

  // An empty list only needs its rotated centroid; a launch with zero blocks is invalid.
  if (num_points == 0) { return; }

  // 6. Launch the single FUSED kernel for subtract, normalize, and binarize.
  RAFT_CUDA_TRY(launch_subtract_normalize_binarize_raw(
    stream.get(), d_XP, d_CP, d_XP_output, d_XP_norm, d_bin_XP, num_points, D));
}

}  // anonymous namespace

void DataQuantizerGPU::quantize_batch_opt_contiguous(const float* d_contiguous_data,
                                                     const float* d_centroid,
                                                     size_t num_points,
                                                     const RotatorGPU& rotator,
                                                     uint32_t* d_short_data,
                                                     float* d_short_data_factors,
                                                     uint8_t* d_long_code,
                                                     float* d_ex_factor,
                                                     float* d_rotated_c)
{
  // 1. Data Transformation:
  data_transformation_batch_opt_contiguous(d_contiguous_data,
                                           d_centroid,
                                           num_points,
                                           rotator,
                                           d_rotated_c,
                                           d_XP_norm.data_handle(),
                                           d_bin_XP.data_handle(),
                                           d_XP.data_handle(),
                                           d_X_and_C_pad.data_handle(),
                                           DIM,
                                           D,
                                           handle_);

  // An empty list has no codes or factors to compute.
  if (num_points == 0) { return; }

  rabitq_codes_and_factors_fused(d_rotated_c,
                                 d_bin_XP.data_handle(),
                                 d_XP.data_handle(),
                                 d_short_data,
                                 d_short_data_factors,
                                 num_points,
                                 D,
                                 handle_);

  // 5. Compute ExRaBitQ quantization codes.
  if (fast_quantize_flag) {
    exrabitq_codes_and_factors_fused(d_bin_XP.data_handle(),
                                     d_XP_norm.data_handle(),
                                     d_XP.data_handle(),
                                     d_long_code,
                                     d_ex_factor,
                                     d_rotated_c,
                                     num_points,
                                     D,
                                     EX_BITS,
                                     const_scaling_factor,
                                     handle_);
  } else {
    exrabitq_codes_and_factors_fused_ori(d_bin_XP.data_handle(),
                                         d_XP_norm.data_handle(),
                                         d_XP.data_handle(),
                                         d_long_code,
                                         d_ex_factor,
                                         d_rotated_c,
                                         num_points,
                                         D,
                                         EX_BITS,
                                         handle_);
  }
}

namespace {

constexpr std::array<float, 9> kTightStart = {
  0,
  0.15,
  0.20,
  0.52,
  0.59,
  0.71,
  0.75,
  0.77,
  0.81,
};

template <typename T>
inline double best_rescale_factor(const T* o_abs, size_t dim, size_t ex_bits)
{
  constexpr double kEps = 1e-5;
  constexpr int kNEnum  = 10;
  double max_o          = *std::max_element(o_abs, o_abs + dim);

  double t_end   = static_cast<double>(((1 << ex_bits) - 1) + kNEnum) / max_o;
  double t_start = t_end * kTightStart[ex_bits];

  std::vector<int> cur_o_bar(dim);
  double sqr_denominator = static_cast<double>(dim) * 0.25;
  double numerator       = 0;

  for (size_t i = 0; i < dim; ++i) {
    int cur      = static_cast<int>((t_start * o_abs[i]) + kEps);
    cur_o_bar[i] = cur;
    sqr_denominator += cur * cur + cur;
    numerator += (cur + 0.5) * o_abs[i];
  }

  std::priority_queue<std::pair<double, size_t>,
                      std::vector<std::pair<double, size_t>>,
                      std::greater<>>
    next_t;

  for (size_t i = 0; i < dim; ++i) {
    next_t.emplace(static_cast<double>(cur_o_bar[i] + 1) / o_abs[i], i);
  }

  double max_ip = 0;
  double t      = 0;

  while (!next_t.empty()) {
    double cur_t     = next_t.top().first;
    size_t update_id = next_t.top().second;
    next_t.pop();

    cur_o_bar[update_id]++;
    int update_o_bar = cur_o_bar[update_id];
    sqr_denominator += 2 * update_o_bar;
    numerator += o_abs[update_id];

    double cur_ip = numerator / std::sqrt(sqr_denominator);
    if (cur_ip > max_ip) {
      max_ip = cur_ip;
      t      = cur_t;
    }

    if (update_o_bar < (1 << ex_bits) - 1) {
      double t_next = static_cast<double>(update_o_bar + 1) / o_abs[update_id];
      if (t_next < t_end) { next_t.emplace(t_next, update_id); }
    }
  }

  return t;
}

}  // anonymous namespace

float DataQuantizerGPU::get_const_scaling_factors(raft::resources const& /*handle*/,
                                                  size_t dim,
                                                  size_t ex_bits)
{
  static std::mutex cache_mutex;
  static std::unordered_map<uint64_t, float> cache;
  const uint64_t key = (static_cast<uint64_t>(dim) << 8) | static_cast<uint64_t>(ex_bits);
  {
    std::lock_guard<std::mutex> guard(cache_mutex);
    if (auto it = cache.find(key); it != cache.end()) { return it->second; }
  }

  constexpr long kConstNum = 100;
  std::mt19937_64 rng(7ULL);
  std::normal_distribution<double> dist(0.0, 1.0);
  std::vector<double> row(dim);

  double sum = 0.0;
  for (long j = 0; j < kConstNum; ++j) {
    double sq_norm = 0.0;
    for (size_t d = 0; d < dim; ++d) {
      const double v = dist(rng);
      row[d]         = v;
      sq_norm += v * v;
    }
    const double inv_norm = (sq_norm > 0.0) ? (1.0 / std::sqrt(sq_norm)) : 0.0;
    for (size_t d = 0; d < dim; ++d) {
      row[d] = std::abs(row[d] * inv_norm);
    }
    sum += best_rescale_factor(row.data(), dim, ex_bits);
  }
  float result = static_cast<float>(sum / kConstNum);
  {
    std::lock_guard<std::mutex> guard(cache_mutex);
    cache.emplace(key, result);
  }
  return result;
}

namespace {

void exrabitq_codes_and_factors_fused_ori(const int* d_bin_XP,
                                          const float* d_XP_norm,
                                          float* d_XP,
                                          uint8_t* d_long_code,
                                          float* d_ex_factor,
                                          const float* d_centroid,
                                          size_t num_points,
                                          size_t D,
                                          size_t EX_BITS,
                                          raft::resources const& handle)
{
  auto stream = raft::resource::get_cuda_stream(handle);
  RAFT_CUDA_TRY(launch_exrabitq_fused_batch_raw(stream.get(),
                                                false,
                                                d_bin_XP,
                                                d_XP_norm,
                                                d_XP,
                                                d_centroid,
                                                num_points,
                                                D,
                                                EX_BITS,
                                                0.0f,
                                                d_long_code,
                                                d_ex_factor));
}

}  // anonymous namespace

float DataQuantizerGPU::get_const_scaling_factors_fully_gpu(size_t dim, size_t ex_bits)
{
  static std::mutex cache_mutex;
  static std::unordered_map<uint64_t, float> cache;
  const uint64_t key = (static_cast<uint64_t>(dim) << 8) | static_cast<uint64_t>(ex_bits);
  {
    std::lock_guard<std::mutex> guard(cache_mutex);
    if (auto it = cache.find(key); it != cache.end()) { return it->second; }
  }

  constexpr long kConstNum = 100;
  rmm::device_uvector<float> d_factors(kConstNum, stream_);

  int block_size = 256;
  if (dim <= 512) block_size = 128;
  if (dim >= 1536) block_size = 512;

  const size_t shared_mem_size  = dim * sizeof(float);
  const unsigned long long seed = static_cast<unsigned long long>(std::time(nullptr));

  RAFT_CUDA_TRY(launch_fully_fused_rescale_raw(stream_.get(),
                                               block_size,
                                               shared_mem_size,
                                               d_factors.data(),
                                               kConstNum,
                                               static_cast<int>(dim),
                                               static_cast<int>(ex_bits),
                                               seed));

  std::array<float, kConstNum> h_factors{};
  raft::copy(h_factors.data(), d_factors.data(), kConstNum, stream_);
  raft::resource::sync_stream(handle_);

  const float sum = std::accumulate(h_factors.begin(), h_factors.end(), 0.0f);
  float result    = sum / kConstNum;
  {
    std::lock_guard<std::mutex> guard(cache_mutex);
    cache.emplace(key, result);
  }
  return result;
}

void DataQuantizerGPU::alloc_buffers(size_t num_points)
{
  const int64_t size_norm = static_cast<int64_t>(num_points) * D;
  const int64_t size_bin  = static_cast<int64_t>(num_points) * D;
  const int64_t size_xp   = static_cast<int64_t>(num_points + 1) * D;

  // Overwrite RAFT device vectors with new allocations
  d_XP_norm     = raft::make_device_vector<float, int64_t>(handle_, size_norm);
  d_bin_XP      = raft::make_device_vector<int, int64_t>(handle_, size_bin);
  d_XP          = raft::make_device_vector<float, int64_t>(handle_, size_xp);
  d_X_and_C_pad = raft::make_device_vector<float, int64_t>(handle_, size_xp);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail

#pragma GCC visibility push(default)
#include <cuda_fp16.h>
#pragma GCC visibility pop
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <optional>
#include <string>

namespace cuvs::neighbors::ivf_rabitq::detail {

cudaError_t launch_precompute_luts_f32_raw(
  cudaStream_t stream, const float* d_query, float* d_lut, size_t num_queries, size_t D);
cudaError_t launch_precompute_luts_fp16_raw(
  cudaStream_t stream, const float* d_query, lut_dtype* d_lut, size_t num_queries, size_t D);
cudaError_t launch_fill_f32_raw(cudaStream_t stream, float* dst, size_t n, float val);
cudaError_t launch_quantize_queries_raw(cudaStream_t stream,
                                        bool rabitq_quantize,
                                        bool use_4bit,
                                        const float* queries,
                                        float* query_ranges,
                                        int8_t* quantized_queries,
                                        float* widths,
                                        uint32_t* packed_queries,
                                        size_t num_queries,
                                        size_t D,
                                        size_t num_bits,
                                        size_t num_words,
                                        float best_rescaling_factor);

template <typename T, typename IdxT>
constexpr int calc_warpsort_block_smem(int num_warps, int k)
{
  const size_t half_warps = static_cast<size_t>((num_warps + 1) / 2);
  const size_t val_bytes  = ((half_warps * sizeof(T) * k + 255u) & ~size_t{255u});
  return static_cast<int>(val_bytes + half_warps * sizeof(IdxT) * k);
}

SearcherGPU::SearcherGPU(raft::resources const& handle,
                         const float* q,
                         size_t d,
                         size_t ex_bits,
                         std::string mode,
                         DataQuantizerGPU::FastQuantizeFactors* fast_quantize_factors,
                         bool rabitq_quantize_flag)
  : D(d), query_(q), rabitq_quantize_flag_(rabitq_quantize_flag), mode_(mode), handle_(handle)
{
  RAFT_EXPECTS(D % 32 == 0, "D (%zu) must be divisible by 32", D);
  RAFT_EXPECTS(
    D % BITS_PER_CHUNK == 0, "D (%zu) must be divisible by BITS_PER_CHUNK (%d)", D, BITS_PER_CHUNK);
  set_unit_q(memory::align_mm<64, float>(D * sizeof(float)));
  set_quant_query(memory::align_mm<64, int16_t>(D * sizeof(int16_t)));
  if (mode_ == "quant4" || mode_ == "quant8") {
    RAFT_EXPECTS(fast_quantize_factors != nullptr,
                 "fast_quantize_factors must be set for quant4/quant8 mode");
    if (mode_ == "quant4") {
      best_rescaling_factor = fast_quantize_factors->const_scaling_factor_4bit;
    } else if (mode_ == "quant8") {
      best_rescaling_factor = fast_quantize_factors->const_scaling_factor_8bit;
    }
  }
}

void SearcherGPU::AllocateSearcherSpace(size_t num_centroids, size_t num_queries)
{
  centroid_distances_ =
    raft::make_device_vector<float, int64_t>(handle_, num_queries * num_centroids);
  q_norms_ = raft::make_device_vector<float, int64_t>(handle_, num_queries);
};

void launchPrecomputeLUTs(const float* d_query,
                          float* d_lut_for_queries,
                          size_t num_queries,
                          size_t D,
                          cuda::stream_ref stream)
{
  RAFT_CUDA_TRY(
    launch_precompute_luts_f32_raw(stream.get(), d_query, d_lut_for_queries, num_queries, D));
}

void SearcherGPU::SearchClusterQueryPairs(
  const IVFGPU& cur_ivf,
  IVFGPU::GPUClusterMeta* d_cluster_meta,
  ClusterQueryPair* d_sorted_pairs,
  size_t num_queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  const float* d_G_k1xSumq,
  const float* d_G_kbxSumq,
  size_t nprobe,
  size_t topk,
  raft::device_matrix_view<float, int64_t, raft::row_major> d_final_dists,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> d_final_pids)
{
  // First allocate space for LUT (fully overwritten by launchPrecomputeLUTs)
  size_t lut_size = num_queries * (D / BITS_PER_CHUNK) * LUT_SIZE * sizeof(float);
  rmm::device_uvector<float> d_lut_for_queries(lut_size / sizeof(float), stream_);
  // precompute LUTS
  launchPrecomputeLUTs(queries.data_handle(), d_lut_for_queries.data(), num_queries, D, stream_);

  // check if the inner products kernel should use block sort to keep a top-k priority queue vs.
  // outputting distances from all vectors in probed clusters
  const bool use_block_sort{topk <= kMaxTopKBlockSort};

  // We minimize max_cluster_size to reduce shared memory usage when the probe clusters do not
  // include the largest cluster. This optimization is expected to be more effective when
  // num_queries and/or nprobe are low.
  uint32_t max_cluster_size;

  // For the intermediate distances (and associated IDs), we want to minimize the allocation both to
  // reduce memory footprint and to avoid unnecessary passes in the final RAFT select_k call. For
  // `use_block_sort = true`, the required allocation is simply num_queries * nprobe * topk. For
  // `use_block_sort = false`, the strategy here is to compute the sum of cluster sizes over all
  // probed clusters for each query, and use the maximum of these sums as the allocation size needed
  // per query. This avoids negative performance impact from any abnormally large cluster when using
  // the global maximum cluster size as the allocation size per query per probe.
  std::optional<size_t> max_probed_vectors_count =
    use_block_sort ? std::nullopt : std::optional<size_t>{0};

  // call utility function to evaluate max_cluster_size and max_probed_vectors_count
  get_max_probed_cluster_size_and_vectors_count(handle_,
                                                d_sorted_pairs,
                                                num_queries * nprobe,
                                                cur_ivf.get_cluster_meta().data_handle(),
                                                num_queries,
                                                max_cluster_size,
                                                max_probed_vectors_count);

  // allocate memory for intermediate output
  size_t n_cols     = use_block_sort ? nprobe * topk : max_probed_vectors_count.value();
  auto d_topk_dists = raft::make_device_matrix<float, int64_t>(handle_, num_queries, n_cols);
  auto d_topk_pids  = raft::make_device_matrix<uint32_t, int64_t>(handle_, num_queries, n_cols);

  // initialize distances
  RAFT_CUDA_TRY(launch_fill_f32_raw(stream_.get(),
                                    d_topk_dists.data_handle(),
                                    d_topk_dists.size(),
                                    std::numeric_limits<float>::infinity()));

  rmm::device_uvector<int> d_query_write_counters(num_queries, stream_);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_query_write_counters.data(), 0, num_queries * sizeof(int), stream_.get()));

  rmm::device_uvector<float> d_topk_threshold_batch(use_block_sort ? num_queries : 0, stream_);
  if (use_block_sort) {
    RAFT_CUDA_TRY(launch_fill_f32_raw(stream_.get(),
                                      d_topk_threshold_batch.data(),
                                      num_queries,
                                      std::numeric_limits<float>::infinity()));
  }
  // Then launch kernel for computation
  size_t num_pairs = num_queries * nprobe;
  uint32_t gridDim{static_cast<uint32_t>(num_pairs)};
  uint32_t blockDim{256};
  size_t num_chunks = D / BITS_PER_CHUNK;
  size_t candidate_storage =
    max_cluster_size * (use_block_sort ? (2 * sizeof(float) /* ip, ip2 */ + sizeof(int) /* idx */)
                                       : sizeof(float) /* ip2 */);
  const int queue_buffer_smem_bytes =
    use_block_sort ? calc_warpsort_block_smem<T, IdxT>(blockDim / 32, kMaxTopKBlockSort) : 0;

  ComputeInnerProductsKernelParams kernelParams;
  kernelParams.d_sorted_pairs          = d_sorted_pairs;
  kernelParams.d_query                 = queries.data_handle();
  kernelParams.d_short_data            = cur_ivf.get_short_data_device();
  kernelParams.d_cluster_meta          = d_cluster_meta;
  kernelParams.d_lut_for_queries_float = d_lut_for_queries.data();
  kernelParams.d_short_factors         = cur_ivf.get_short_factors_batch_device();
  kernelParams.d_G_k1xSumq             = d_G_k1xSumq;
  kernelParams.d_G_kbxSumq             = d_G_kbxSumq;
  kernelParams.d_centroid_distances    = get_centroid_distances();
  kernelParams.topk                    = topk;
  kernelParams.num_queries             = num_queries;
  kernelParams.nprobe                  = nprobe;
  kernelParams.num_pairs               = num_pairs;
  kernelParams.num_centroids           = cur_ivf.get_num_centroids();
  kernelParams.D                       = D;
  kernelParams.d_threshold             = d_topk_threshold_batch.data();
  kernelParams.max_candidates_per_pair = max_cluster_size;
  kernelParams.max_candidates_per_query =
    use_block_sort ? 0 /* unused */ : max_probed_vectors_count.value();
  kernelParams.ex_bits      = cur_ivf.get_ex_bits();
  kernelParams.d_long_code  = cur_ivf.get_long_code_device();
  kernelParams.d_ex_factor  = reinterpret_cast<const float*>(cur_ivf.get_ex_factor_device());
  kernelParams.d_pids       = cur_ivf.get_ids_device();
  kernelParams.d_topk_dists = d_topk_dists.data_handle();
  kernelParams.d_topk_pids  = d_topk_pids.data_handle();
  kernelParams.d_query_write_counters = d_query_write_counters.data();

  if (cur_ivf.get_ex_bits() != 0) {
    size_t shared_mem_size =
      num_chunks * LUT_SIZE * sizeof(float) + candidate_storage + queue_buffer_smem_bytes;
    auto jit_launcher = use_block_sort ? make_compute_inner_products_with_lut_block_sort_launcher(
                                           cur_ivf.get_ex_bits(), /*with_ex=*/true)
                                       : make_compute_inner_products_with_lut_launcher(
                                           cur_ivf.get_ex_bits(), /*with_ex=*/true);
    auto const& kernel_launcher = [&]() -> void {
      jit_launcher->dispatch<compute_inner_products_with_lut_func_t>(
        stream_.get(), gridDim, blockDim, shared_mem_size, kernelParams);
    };
    cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<
      compute_inner_products_with_lut_func_t>(
      static_cast<std::uint32_t>(shared_mem_size), kernel_launcher, jit_launcher->get_kernel());
  } else {
    size_t shared_mem_size =
      std::max(num_chunks * LUT_SIZE * sizeof(float) +
                 (use_block_sort ? max_cluster_size * (sizeof(float) + sizeof(int)) : 0),
               (size_t)queue_buffer_smem_bytes);
    auto jit_launcher = use_block_sort ? make_compute_inner_products_with_lut_block_sort_launcher(
                                           /*ex_bits=*/0, /*with_ex=*/false)
                                       : make_compute_inner_products_with_lut_launcher(
                                           /*ex_bits=*/0, /*with_ex=*/false);
    auto const& kernel_launcher = [&]() -> void {
      jit_launcher->dispatch<compute_inner_products_with_lut_func_t>(
        stream_.get(), gridDim, blockDim, shared_mem_size, kernelParams);
    };
    cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<
      compute_inner_products_with_lut_func_t>(
      static_cast<std::uint32_t>(shared_mem_size), kernel_launcher, jit_launcher->get_kernel());
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // merge results from different blocks
  cuvs::selection::select_k(
    handle_,
    raft::make_device_matrix_view<const float, int64_t>(
      d_topk_dists.data_handle(), num_queries, n_cols),
    std::make_optional(raft::make_device_matrix_view<const uint32_t, int64_t>(
      d_topk_pids.data_handle(), num_queries, n_cols)),
    d_final_dists,
    d_final_pids,
    /*select_min=*/true,
    /*sorted=*/false);
}

void launchPrecomputeLUTs_fp16(const float* d_query,
                               lut_dtype* d_lut_for_queries,
                               size_t num_queries,
                               size_t D,
                               cudaStream_t stream)
{
  RAFT_CUDA_TRY(
    launch_precompute_luts_fp16_raw(stream, d_query, d_lut_for_queries, num_queries, D));
}

// optimize shared memory usage using (1) fp16 (2) shared memory reuse in the kernel
void SearcherGPU::SearchClusterQueryPairsSharedMemOpt(
  const IVFGPU& cur_ivf,
  IVFGPU::GPUClusterMeta* d_cluster_meta,
  ClusterQueryPair* d_sorted_pairs,
  size_t num_queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  const float* d_G_k1xSumq,
  const float* d_G_kbxSumq,
  size_t nprobe,
  size_t topk,
  raft::device_matrix_view<float, int64_t, raft::row_major> d_final_dists,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> d_final_pids)
{
  // Using FP16 for storage

  // Allocate space for LUT with reduced precision (fully overwritten by launchPrecomputeLUTs_fp16)
  size_t lut_elements = num_queries * (cur_ivf.get_num_padded_dim() / BITS_PER_CHUNK) * LUT_SIZE;
  size_t lut_size     = lut_elements * sizeof(lut_dtype);

  rmm::device_uvector<lut_dtype> d_lut_for_queries(lut_elements, stream_);

  // Precompute LUTs
  launchPrecomputeLUTs_fp16(queries.data_handle(),
                            d_lut_for_queries.data(),
                            num_queries,
                            cur_ivf.get_num_padded_dim(),
                            stream_.get());

  // check if the inner products kernel should use block sort to keep a top-k priority queue vs.
  // outputting distances from all vectors in probed clusters
  const bool use_block_sort{topk <= kMaxTopKBlockSort};

  // We minimize max_cluster_size to reduce shared memory usage when the probe clusters do not
  // include the largest cluster. This optimization is expected to be more effective when
  // num_queries and/or nprobe are low.
  uint32_t max_cluster_size;

  // For the intermediate distances (and associated IDs), we want to minimize the allocation both to
  // reduce memory footprint and to avoid unnecessary passes in the final RAFT select_k call. For
  // `use_block_sort = true`, the required allocation is simply num_queries * nprobe * topk. For
  // `use_block_sort = false`, the strategy here is to compute the sum of cluster sizes over all
  // probed clusters for each query, and use the maximum of these sums as the allocation size needed
  // per query. This avoids negative performance impact from any abnormally large cluster when using
  // the global maximum cluster size as the allocation size per query per probe.
  std::optional<size_t> max_probed_vectors_count =
    use_block_sort ? std::nullopt : std::optional<size_t>{0};

  // call utility function to evaluate max_cluster_size and max_probed_vectors_count
  get_max_probed_cluster_size_and_vectors_count(handle_,
                                                d_sorted_pairs,
                                                num_queries * nprobe,
                                                cur_ivf.get_cluster_meta().data_handle(),
                                                num_queries,
                                                max_cluster_size,
                                                max_probed_vectors_count);

  // allocate memory for intermediate output
  size_t n_cols     = use_block_sort ? nprobe * topk : max_probed_vectors_count.value();
  auto d_topk_dists = raft::make_device_matrix<float, int64_t>(handle_, num_queries, n_cols);
  auto d_topk_pids  = raft::make_device_matrix<uint32_t, int64_t>(handle_, num_queries, n_cols);

  // initialize distances
  RAFT_CUDA_TRY(launch_fill_f32_raw(stream_.get(),
                                    d_topk_dists.data_handle(),
                                    d_topk_dists.size(),
                                    std::numeric_limits<float>::infinity()));

  rmm::device_uvector<int> d_query_write_counters(num_queries, stream_);
  RAFT_CUDA_TRY(
    cudaMemsetAsync(d_query_write_counters.data(), 0, num_queries * sizeof(int), stream_.get()));

  rmm::device_uvector<float> d_topk_threshold_batch(use_block_sort ? num_queries : 0, stream_);
  if (use_block_sort) {
    RAFT_CUDA_TRY(launch_fill_f32_raw(stream_.get(),
                                      d_topk_threshold_batch.data(),
                                      num_queries,
                                      std::numeric_limits<float>::infinity()));
  }
  // Then launch kernel for computation
  size_t num_pairs = num_queries * nprobe;
  uint32_t gridDim{static_cast<uint32_t>(num_pairs)};
  uint32_t blockDim{256};
  const int queue_buffer_smem_bytes =
    use_block_sort ? calc_warpsort_block_smem<T, IdxT>(blockDim / 32, kMaxTopKBlockSort) : 0;
  ComputeInnerProductsKernelParams kernelParams;
  kernelParams.d_sorted_pairs          = d_sorted_pairs;
  kernelParams.d_query                 = queries.data_handle();
  kernelParams.d_short_data            = cur_ivf.get_short_data_device();
  kernelParams.d_cluster_meta          = d_cluster_meta;
  kernelParams.d_lut_for_queries_half  = d_lut_for_queries.data();
  kernelParams.d_short_factors         = cur_ivf.get_short_factors_batch_device();
  kernelParams.d_G_k1xSumq             = d_G_k1xSumq;
  kernelParams.d_G_kbxSumq             = d_G_kbxSumq;
  kernelParams.d_centroid_distances    = get_centroid_distances();
  kernelParams.topk                    = topk;
  kernelParams.num_queries             = num_queries;
  kernelParams.nprobe                  = nprobe;
  kernelParams.num_pairs               = num_pairs;
  kernelParams.num_centroids           = cur_ivf.get_num_centroids();
  kernelParams.D                       = D;
  kernelParams.d_threshold             = d_topk_threshold_batch.data();
  kernelParams.max_candidates_per_pair = max_cluster_size;
  kernelParams.max_candidates_per_query =
    use_block_sort ? 0 /* unused */ : max_probed_vectors_count.value();
  kernelParams.ex_bits      = cur_ivf.get_ex_bits();
  kernelParams.d_long_code  = cur_ivf.get_long_code_device();
  kernelParams.d_ex_factor  = reinterpret_cast<const float*>(cur_ivf.get_ex_factor_device());
  kernelParams.d_pids       = cur_ivf.get_ids_device();
  kernelParams.d_topk_dists = d_topk_dists.data_handle();
  kernelParams.d_topk_pids  = d_topk_pids.data_handle();
  kernelParams.d_query_write_counters = d_query_write_counters.data();

  if (cur_ivf.get_ex_bits() != 0) {
    size_t query_storage = D * sizeof(float);  // For shared query vector
    size_t first_part_shared_mem =
      use_block_sort ? std::max(lut_size / num_queries, max_cluster_size * (sizeof(float)))
                     : (lut_size / num_queries);
    size_t second_part_shared_mem =
      max_cluster_size * (sizeof(float) + (use_block_sort ? sizeof(int) : 0));
    size_t third_part_shared_mem = use_block_sort ? query_storage : 0;
    // queue buffer reuses first 3 parts
    size_t shared_mem_size =
      std::max(first_part_shared_mem + second_part_shared_mem + third_part_shared_mem,
               (size_t)queue_buffer_smem_bytes);
    auto jit_launcher           = use_block_sort
                                    ? make_compute_inner_products_with_lut16_opt_block_sort_launcher(
                              cur_ivf.get_ex_bits(), /*with_ex=*/true)
                                    : make_compute_inner_products_with_lut16_opt_launcher(
                              cur_ivf.get_ex_bits(), /*with_ex=*/true);
    auto const& kernel_launcher = [&]() -> void {
      jit_launcher->dispatch<compute_inner_products_with_lut_func_t>(
        stream_.get(), gridDim, blockDim, shared_mem_size, kernelParams);
    };
    cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<
      compute_inner_products_with_lut_func_t>(
      static_cast<std::uint32_t>(shared_mem_size), kernel_launcher, jit_launcher->get_kernel());
  } else {
    size_t first_part_shared_mem = lut_size / num_queries;
    size_t second_part_shared_mem =
      use_block_sort ? max_cluster_size * (sizeof(float) + sizeof(int)) : 0;
    // queue buffer reuses first 2 parts
    size_t shared_mem_size =
      std::max(first_part_shared_mem + second_part_shared_mem, (size_t)queue_buffer_smem_bytes);
    auto jit_launcher           = use_block_sort
                                    ? make_compute_inner_products_with_lut16_opt_block_sort_launcher(
                              /*ex_bits=*/0, /*with_ex=*/false)
                          : make_compute_inner_products_with_lut16_opt_launcher(
                              /*ex_bits=*/0, /*with_ex=*/false);
    auto const& kernel_launcher = [&]() -> void {
      jit_launcher->dispatch<compute_inner_products_with_lut_func_t>(
        stream_.get(), gridDim, blockDim, shared_mem_size, kernelParams);
    };
    cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<
      compute_inner_products_with_lut_func_t>(
      static_cast<std::uint32_t>(shared_mem_size), kernel_launcher, jit_launcher->get_kernel());
  }
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // merge results from different blocks
  cuvs::selection::select_k(
    handle_,
    raft::make_device_matrix_view<const float, int64_t>(
      d_topk_dists.data_handle(), num_queries, n_cols),
    std::make_optional(raft::make_device_matrix_view<const uint32_t, int64_t>(
      d_topk_pids.data_handle(), num_queries, n_cols)),
    d_final_dists,
    d_final_pids,
    /*select_min=*/true,
    /*sorted=*/false);
}

void SearcherGPU::SearchClusterQueryPairsQuantizeQuery(
  const IVFGPU& cur_ivf,
  IVFGPU::GPUClusterMeta* d_cluster_meta,
  ClusterQueryPair* d_sorted_pairs,
  size_t num_queries,
  raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
  const float* d_G_k1xSumq,
  const float* d_G_kbxSumq,
  size_t nprobe,
  size_t topk,
  raft::device_matrix_view<float, int64_t, raft::row_major> d_final_dists,
  raft::device_matrix_view<uint32_t, int64_t, raft::row_major> d_final_pids,
  bool use_4bit  // Add parameter to choose 4-bit or 8-bit
)
{
  // check if the inner products kernel should use block sort to keep a top-k priority queue vs.
  // outputting distances from all vectors in probed clusters
  const bool use_block_sort{topk <= kMaxTopKBlockSort};

  // query quantize
  const int num_bits  = use_4bit ? 4 : 8;  // Choose bit width
  const int num_words = (cur_ivf.get_num_padded_dim() + 31) / 32;

  // Allocate memory for quantization
  auto d_query_write_counters = raft::make_device_vector<int, int64_t>(handle_, num_queries);
  auto d_query_ranges         = raft::make_device_vector<float, int64_t>(handle_, 0);
  auto d_widths               = raft::make_device_vector<float, int64_t>(handle_, 0);
  auto d_quantized_queries    = raft::make_device_vector<int8_t, int64_t>(handle_, 0);
  auto d_packed_queries       = raft::make_device_vector<uint32_t, int64_t>(handle_, 0);
  auto d_topk_threshold_batch = raft::make_device_vector<float, int64_t>(handle_, 0);
  if (use_block_sort) {
    d_query_ranges      = raft::make_device_vector<float, int64_t>(handle_, num_queries * 2);
    d_widths            = raft::make_device_vector<float, int64_t>(handle_, num_queries);
    d_quantized_queries = raft::make_device_vector<int8_t, int64_t>(
      handle_, num_queries * cur_ivf.get_num_padded_dim());
    d_packed_queries =
      raft::make_device_vector<uint32_t, int64_t>(handle_, num_queries * num_bits * num_words);
    d_topk_threshold_batch = raft::make_device_vector<float, int64_t>(handle_, num_queries);
  }

  if (use_block_sort) {
    RAFT_CUDA_TRY(launch_quantize_queries_raw(stream_.get(),
                                              rabitq_quantize_flag_,
                                              use_4bit,
                                              queries.data_handle(),
                                              d_query_ranges.data_handle(),
                                              d_quantized_queries.data_handle(),
                                              d_widths.data_handle(),
                                              d_packed_queries.data_handle(),
                                              num_queries,
                                              cur_ivf.get_num_padded_dim(),
                                              num_bits,
                                              num_words,
                                              best_rescaling_factor));
  }

  // We minimize max_cluster_size to reduce shared memory usage when the probe clusters do not
  // include the largest cluster. This optimization is expected to be more effective when
  // num_queries and/or nprobe are low.
  uint32_t max_cluster_size;

  // For the intermediate distances (and associated IDs), we want to minimize the allocation both to
  // reduce memory footprint and to avoid unnecessary passes in the final RAFT select_k call. For
  // `use_block_sort = true`, the required allocation is simply num_queries * nprobe * topk. For
  // `use_block_sort = false`, the strategy here is to compute the sum of cluster sizes over all
  // probed clusters for each query, and use the maximum of these sums as the allocation size needed
  // per query. This avoids negative performance impact from any abnormally large cluster when using
  // the global maximum cluster size as the allocation size per query per probe.
  std::optional<size_t> max_probed_vectors_count =
    use_block_sort ? std::nullopt : std::optional<size_t>{0};

  // call utility function to evaluate max_cluster_size and max_probed_vectors_count
  get_max_probed_cluster_size_and_vectors_count(handle_,
                                                d_sorted_pairs,
                                                num_queries * nprobe,
                                                cur_ivf.get_cluster_meta().data_handle(),
                                                num_queries,
                                                max_cluster_size,
                                                max_probed_vectors_count);

  // allocate memory for intermediate output
  size_t n_cols     = use_block_sort ? nprobe * topk : max_probed_vectors_count.value();
  auto d_topk_dists = raft::make_device_matrix<float, int64_t>(handle_, num_queries, n_cols);
  auto d_topk_pids  = raft::make_device_matrix<uint32_t, int64_t>(handle_, num_queries, n_cols);

  // initialize distances
  RAFT_CUDA_TRY(launch_fill_f32_raw(stream_.get(),
                                    d_topk_dists.data_handle(),
                                    d_topk_dists.size(),
                                    std::numeric_limits<float>::infinity()));

  RAFT_CUDA_TRY(cudaMemsetAsync(
    d_query_write_counters.data_handle(), 0, num_queries * sizeof(int), stream_.get()));

  if (use_block_sort) {
    RAFT_CUDA_TRY(launch_fill_f32_raw(stream_.get(),
                                      d_topk_threshold_batch.data_handle(),
                                      num_queries,
                                      std::numeric_limits<float>::infinity()));
  }

  // Launch modified kernel with packed queries instead of LUT
  size_t num_pairs = num_queries * nprobe;
  uint32_t gridDim{static_cast<uint32_t>(num_pairs)};
  uint32_t blockDim{256};

  // Recalculate shared memory for new approach
  size_t query_storage = D * sizeof(float);  // For shared query vector
  const int queue_buffer_smem_bytes =
    use_block_sort ? calc_warpsort_block_smem<T, IdxT>(blockDim / 32, kMaxTopKBlockSort) : 0;

  // Now we need: packed query bits, candidate storage, and query vector
  // this part is also used to store ip2 results
  size_t packed_query_size =
    std::max((use_block_sort ? (num_bits * num_words * sizeof(uint32_t)) : 0),
             max_cluster_size * sizeof(float));
  size_t candidate_storage = use_block_sort ? max_cluster_size * (sizeof(float) + sizeof(int)) : 0;
  size_t shared_mem_size   = std::max(packed_query_size + candidate_storage + query_storage,
                                    (size_t)queue_buffer_smem_bytes);

  ComputeInnerProductsKernelParams kernelParams;
  kernelParams.d_sorted_pairs          = d_sorted_pairs;
  kernelParams.d_query                 = queries.data_handle();
  kernelParams.d_short_data            = cur_ivf.get_short_data_device();
  kernelParams.d_cluster_meta          = d_cluster_meta;
  kernelParams.d_packed_queries        = d_packed_queries.data_handle();
  kernelParams.d_widths                = d_widths.data_handle();
  kernelParams.d_short_factors         = cur_ivf.get_short_factors_batch_device();
  kernelParams.d_G_k1xSumq             = d_G_k1xSumq;
  kernelParams.d_G_kbxSumq             = d_G_kbxSumq;
  kernelParams.d_centroid_distances    = get_centroid_distances();
  kernelParams.topk                    = topk;
  kernelParams.num_queries             = num_queries;
  kernelParams.nprobe                  = nprobe;
  kernelParams.num_pairs               = num_pairs;
  kernelParams.num_centroids           = cur_ivf.get_num_centroids();
  kernelParams.D                       = D;
  kernelParams.d_threshold             = d_topk_threshold_batch.data_handle();
  kernelParams.max_candidates_per_pair = max_cluster_size;
  kernelParams.max_candidates_per_query =
    use_block_sort ? 0 /* unused */ : max_probed_vectors_count.value();
  kernelParams.ex_bits      = cur_ivf.get_ex_bits();
  kernelParams.d_long_code  = cur_ivf.get_long_code_device();
  kernelParams.d_ex_factor  = reinterpret_cast<const float*>(cur_ivf.get_ex_factor_device());
  kernelParams.d_pids       = cur_ivf.get_ids_device();
  kernelParams.d_topk_dists = d_topk_dists.data_handle();
  kernelParams.d_topk_pids  = d_topk_pids.data_handle();
  kernelParams.d_query_write_counters = d_query_write_counters.data_handle();
  kernelParams.num_bits               = num_bits;
  kernelParams.num_words              = num_words;

  const int num_bits_for_dispatch = use_4bit ? 4 : 8;
  const bool with_ex              = (cur_ivf.get_ex_bits() != 0);
  auto jit_launcher = use_block_sort ? make_compute_inner_products_with_bitwise_block_sort_launcher(
                                         num_bits_for_dispatch, cur_ivf.get_ex_bits(), with_ex)
                                     : make_compute_inner_products_with_bitwise_launcher(
                                         cur_ivf.get_ex_bits(), with_ex);
  auto const& kernel_launcher = [&]() -> void {
    jit_launcher->dispatch<compute_inner_products_with_lut_func_t>(
      stream_.get(), gridDim, blockDim, shared_mem_size, kernelParams);
  };
  cuvs::neighbors::detail::safely_launch_kernel_with_smem_size<
    compute_inner_products_with_lut_func_t>(
    static_cast<std::uint32_t>(shared_mem_size), kernel_launcher, jit_launcher->get_kernel());
  RAFT_CUDA_TRY(cudaPeekAtLastError());

  // Merge results
  cuvs::selection::select_k(
    handle_,
    raft::make_device_matrix_view<const float, int64_t>(
      d_topk_dists.data_handle(), num_queries, n_cols),
    std::make_optional(raft::make_device_matrix_view<const uint32_t, int64_t>(
      d_topk_pids.data_handle(), num_queries, n_cols)),
    d_final_dists,
    d_final_pids,
    /*select_min=*/true,
    /*sorted=*/false);
}

}  // namespace cuvs::neighbors::ivf_rabitq::detail

namespace cuvs::neighbors::ivf_rabitq {

namespace detail {

using namespace cuvs::spatial::knn::detail;  // NOLINT

template <typename T, typename IdxT, typename accessor>
auto build(raft::resources const& handle,
           const index_params& params,
           raft::mdspan<const T, raft::matrix_extent<IdxT>, raft::row_major, accessor> dataset)
  -> cuvs::neighbors::ivf_rabitq::index<IdxT>
{
  IdxT n_rows = dataset.extent(0);
  IdxT dim    = dataset.extent(1);
  raft::common::nvtx::range<cuvs::common::nvtx::domain::cuvs> fun_scope(
    "ivf_rabitq::build(%zu, %u)", size_t(n_rows), dim);
  static_assert(std::is_same_v<T, float>, "Unsupported data type");

  RAFT_EXPECTS(n_rows > 0 && dim > 0, "empty dataset");
  RAFT_EXPECTS(n_rows >= params.n_lists, "number of rows can't be less than n_lists");

  // Calculate dataset size and available workspace once
  size_t dataset_bytes             = sizeof(T) * n_rows * dim;
  size_t available_workspace       = raft::resource::get_workspace_free_bytes(handle);
  constexpr size_t kTolerableRatio = 4;

  cuda::mr::device_resource_ref device_memory = raft::resource::get_workspace_resource_ref(handle);
  // If the dataset is small enough to comfortably fit into device memory, put it there.
  // Otherwise, use the managed memory.
  cuda::mr::device_resource_ref big_memory_resource =
    raft::resource::get_large_workspace_resource_ref(handle);
  if (dataset_bytes * kTolerableRatio < available_workspace) {
    big_memory_resource = device_memory;
  }

  auto stream = raft::resource::get_cuda_stream(handle);

  // Determine if we should use streaming construction
  bool use_streaming            = false;
  const float* host_dataset_ptr = nullptr;

  // Check if dataset is already on device
  auto dataset_residency = utils::check_pointer_residency(dataset.data_handle());
  bool dataset_on_device = (dataset_residency == utils::pointer_residency::device_only);

  // If dataset is on host, check if we should use streaming construction
  if (!dataset_on_device) {
    // Use streaming if explicitly requested or if dataset doesn't fit comfortably
    if (params.force_streaming || dataset_bytes * kTolerableRatio >= available_workspace) {
      use_streaming    = true;
      host_dataset_ptr = dataset.data_handle();
      if (params.force_streaming) {
        RAFT_LOG_INFO(
          "Using streaming construction: explicitly requested via force_streaming parameter");
      } else {
        RAFT_LOG_INFO(
          "Using streaming construction: dataset size (%.2f GB) exceeds comfortable GPU memory "
          "limit",
          dataset_bytes / (1024.0 * 1024.0 * 1024.0));
      }
    }
  }

  // create device view of dataset (only if not using streaming)
  auto d_dataset_array =
    raft::make_device_mdarray<T>(handle, big_memory_resource, raft::make_extents<int64_t>(0, 0));
  auto d_dataset_view =
    raft::make_mdspan(dataset.data_handle(), raft::make_extents<int64_t>(n_rows, dim));

  if (!use_streaming && !dataset_on_device) {
    try {
      d_dataset_array = raft::make_device_mdarray<T>(
        handle, big_memory_resource, raft::make_extents<int64_t>(n_rows, dim));
    } catch (raft::logic_error& e) {
      RAFT_LOG_ERROR(
        "Insufficient memory for full GPU construction. Please decrease "
        "dataset size, or set large_workspace_resource appropriately.");
      throw;
    }
    raft::copy(d_dataset_array.data_handle(), dataset.data_handle(), n_rows * dim, stream);
    d_dataset_view = d_dataset_array.view();
  }

  auto dataset_const_view = raft::make_const_mdspan(d_dataset_view);
  rmm::device_uvector<float> cluster_centers(params.n_lists * dim, stream, big_memory_resource);
  rmm::device_uvector<uint32_t> labels(n_rows, stream, big_memory_resource);

  // Scope for kmeans training set allocation.
  {
    raft::random::RngState random_state{137};
    size_t n_rows_train =
      std::min(static_cast<size_t>(n_rows),
               static_cast<size_t>(params.max_train_points_per_cluster) * params.n_lists);

    // Besides just sampling, we transform the input dataset into floats to make it easier
    // to use gemm operations from cublas.
    auto trainset =
      raft::make_device_mdarray<T>(handle, big_memory_resource, raft::make_extents<int64_t>(0, 0));
    try {
      trainset = raft::make_device_mdarray<T>(
        handle, big_memory_resource, raft::make_extents<int64_t>(n_rows_train, dim));
    } catch (raft::logic_error& e) {
      RAFT_LOG_ERROR(
        "Insufficient memory for kmeans training set allocation. Please decrease "
        "max_train_points_per_cluster, or set large_workspace_resource appropriately.");
      throw;
    }
    cuvs::core::detail::sample_rows(handle, random_state, dataset, trainset.view());

    // perform k-means clustering
    // NB: here cluster_centers is used as if it is [n_clusters, data_dim] not [n_clusters,
    // dim_ext]!
    auto centers_view =
      raft::make_device_matrix_view<float, int64_t>(cluster_centers.data(), params.n_lists, dim);
    cuvs::cluster::kmeans::balanced_params kmeans_params;
    kmeans_params.n_iters = params.kmeans_n_iters;
    kmeans_params.metric  = cuvs::distance::DistanceType::L2Expanded;
    // find cluster labels for dataset vectors
    auto labels_view = raft::make_device_vector_view<uint32_t, int64_t>(labels.data(), n_rows);
    auto centers_const_view = raft::make_device_matrix_view<const float, int64_t>(
      cluster_centers.data(), params.n_lists, dim);
    cuvs::cluster::kmeans::fit(
      handle, kmeans_params, raft::make_const_mdspan(trainset.view()), centers_view);
    if (use_streaming) {
      // The full dataset lives on host (it doesn't fit comfortably in device memory, which is
      // why we stream). `predict` launches device kernels, so it can't read the host pointer
      // directly. Compute cluster labels in device-sized batches: copy each chunk to the GPU and
      // predict into the matching slice of `labels`.
      size_t batch_rows =
        std::min(static_cast<size_t>(n_rows), std::max<size_t>(1, params.streaming_batch_size));
      auto d_batch = raft::make_device_mdarray<T>(
        handle, big_memory_resource, raft::make_extents<int64_t>(batch_rows, dim));
      for (size_t row_start = 0; row_start < static_cast<size_t>(n_rows); row_start += batch_rows) {
        size_t rows = std::min(batch_rows, static_cast<size_t>(n_rows) - row_start);
        raft::copy(d_batch.data_handle(), host_dataset_ptr + row_start * dim, rows * dim, stream);
        auto batch_view =
          raft::make_device_matrix_view<const float, int64_t>(d_batch.data_handle(), rows, dim);
        auto batch_labels =
          raft::make_device_vector_view<uint32_t, int64_t>(labels.data() + row_start, rows);
        cuvs::cluster::kmeans::predict(
          handle, kmeans_params, batch_view, centers_const_view, batch_labels);
      }
    } else {
      cuvs::cluster::kmeans::predict(
        handle, kmeans_params, dataset_const_view, centers_const_view, labels_view);
    }
  }

  index<IdxT> index(handle, n_rows, dim, params.n_lists, params.bits_per_dim);

  // Call RaBitQ index construct - use streaming if dataset doesn't fit in GPU memory
  if (use_streaming) {
    index.rabitq_index().construct_on_gpu_streaming(host_dataset_ptr,
                                                    cluster_centers.data(),
                                                    labels.data(),
                                                    params.fast_quantize_flag,
                                                    params.streaming_batch_size);
  } else {
    index.rabitq_index().construct_on_gpu(d_dataset_view.data_handle(),
                                          cluster_centers.data(),
                                          labels.data(),
                                          params.fast_quantize_flag);
  }

  return index;
}

template <typename T, typename IdxT>
void search(raft::resources const& handle,
            const search_params& params,
            index<IdxT>& idx,
            raft::device_matrix_view<const T, IdxT, raft::row_major> queries,
            raft::device_matrix_view<IdxT, IdxT, raft::row_major> neighbors,
            raft::device_matrix_view<float, IdxT, raft::row_major> distances)
{
  auto stream = raft::resource::get_cuda_stream(handle).get();

  size_t NQ = queries.extent(0);
  size_t k  = neighbors.extent(1);
  if (NQ == 0 || k == 0 || params.n_probes == 0) return;
  size_t dim = queries.extent(1);

  RAFT_EXPECTS(neighbors.extent(0) == static_cast<IdxT>(NQ),
               "neighbors rows must equal queries rows");
  RAFT_EXPECTS(distances.extent(0) == static_cast<IdxT>(NQ),
               "distances rows must equal queries rows");
  RAFT_EXPECTS(distances.extent(1) == static_cast<IdxT>(k),
               "distances cols must equal neighbors cols");
  RAFT_EXPECTS(dim == static_cast<size_t>(idx.dim()),
               "query dimensionality (%zu) must match index dimensionality (%u)",
               dim,
               idx.dim());
  RAFT_EXPECTS(params.n_probes <= idx.rabitq_index().get_num_centroids(),
               "n_probes (%u) cannot exceed number of IVF lists (%zu)",
               params.n_probes,
               idx.rabitq_index().get_num_centroids());

  auto padded_dim      = idx.rabitq_index().get_num_padded_dim();
  auto rotated_queries = raft::make_device_matrix<T, int64_t>(handle, NQ, padded_dim);
  if (padded_dim == dim) {
    // TODO: replace RotatorGPU::rotate with cuVS/RAFT primitives
    idx.rabitq_index().rotator().rotate(
      handle, queries.data_handle(), rotated_queries.data_handle(), NQ);
  } else {
    auto padded_queries = raft::make_device_matrix<T, int64_t>(handle, NQ, padded_dim);
    RAFT_CUDA_TRY(
      cudaMemsetAsync(padded_queries.data_handle(), 0, sizeof(T) * NQ * padded_dim, stream));
    RAFT_CUDA_TRY(cudaMemcpy2DAsync(padded_queries.data_handle(),
                                    sizeof(T) * padded_dim,
                                    queries.data_handle(),
                                    sizeof(T) * dim,
                                    sizeof(T) * dim,
                                    NQ,
                                    cudaMemcpyDefault,
                                    stream));
    // TODO: replace RotatorGPU::rotate with cuVS/RAFT primitives
    idx.rabitq_index().rotator().rotate(
      handle, padded_queries.data_handle(), rotated_queries.data_handle(), NQ);
  }

  auto search_mode_to_string = [](search_mode mode) -> std::string {
    switch (mode) {
      case search_mode::LUT16: return std::string("lut16");
      case search_mode::LUT32: return std::string("lut32");
      case search_mode::QUANT4: return std::string("quant4");
      case search_mode::QUANT8: return std::string("quant8");
      default: RAFT_FAIL("Invalid search mode");
    }
  };
  detail::SearcherGPU searcher(handle,
                               rotated_queries.data_handle(),
                               padded_dim,
                               idx.rabitq_index().get_ex_bits(),
                               search_mode_to_string(params.mode),
                               idx.rabitq_index().quantizer().get_query_scaling_factor(),
                               /* rabitq_quantize_flag = */ true);
  searcher.AllocateSearcherSpace(idx.rabitq_index().get_num_centroids(), NQ);

  auto final_ids = raft::make_device_matrix<uint32_t, int64_t>(handle, NQ, k);
  auto queries_view =
    raft::make_device_matrix_view<const T, int64_t>(rotated_queries.data_handle(), NQ, padded_dim);

  if (params.mode == search_mode::LUT32) {
    idx.rabitq_index().BatchClusterSearch(
      queries_view, k, params.n_probes, searcher, NQ, distances, final_ids.view());
  } else if (params.mode == search_mode::LUT16) {
    // test v3 lut using fp16
    idx.rabitq_index().BatchClusterSearchLUT16(
      queries_view, k, params.n_probes, searcher, NQ, distances, final_ids.view());
  } else if (params.mode == search_mode::QUANT8) {
    idx.rabitq_index().BatchClusterSearchQuantizeQuery(
      queries_view, k, params.n_probes, searcher, NQ, distances, final_ids.view(), 8);
  } else if (params.mode == search_mode::QUANT4) {
    idx.rabitq_index().BatchClusterSearchQuantizeQuery(
      queries_view, k, params.n_probes, searcher, NQ, distances, final_ids.view(), 4);
  }

  // cast data in final_ids to array of IdxT in neighbors
  static_assert(std::is_same_v<IdxT, int64_t>);
  detail::cast_u32_to_i64(raft::resource::get_cuda_stream(handle),
                          final_ids.data_handle(),
                          neighbors.data_handle(),
                          static_cast<size_t>(NQ) * static_cast<size_t>(k));
}

template <typename IdxT>
void serialize(raft::resources const& handle, const std::string& filename, index<IdxT>& index)
{
  // Save the index to a file.
  index.rabitq_index().save(filename.c_str());
}

template <typename IdxT>
void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::ivf_rabitq::index<IdxT>* index)
{
  index->rabitq_index().load(filename.c_str());
}

}  // namespace detail

template <typename IdxT>
index<IdxT>::index(raft::resources const& handle)
  // this constructor is just for a temporary index, for use in the deserialization
  // api. all the parameters here will get replaced with loaded values - that aren't
  // necessarily known ahead of time before deserialization.
  // TODO: do we even need a handle here - could just construct one?
  : rabitq_index_(std::make_unique<detail::IVFGPU>(handle))
{
}

template <typename IdxT>
index<IdxT>::index(raft::resources const& handle,
                   size_t n_rows,
                   uint32_t dim,
                   uint32_t n_lists,
                   uint32_t bits_per_dim)
{
  RAFT_EXPECTS(bits_per_dim >= 1 && bits_per_dim <= 9, "Unsupported bits_per_dim");
  rabitq_index_ = std::make_unique<detail::IVFGPU>(handle, n_rows, dim, n_lists, bits_per_dim);
}

template <typename IdxT>
index<IdxT>::index(index&&) = default;

template <typename IdxT>
auto index<IdxT>::operator=(index&&) -> index<IdxT>& = default;

template <typename IdxT>
index<IdxT>::~index() = default;

template struct index<int64_t>;

template <typename IdxT>
detail::IVFGPU& index<IdxT>::rabitq_index() noexcept
{
  return *rabitq_index_;
}

template <typename IdxT>
uint32_t index<IdxT>::dim() const noexcept
{
  return rabitq_index_->get_num_dimensions();
}

template <typename IdxT>
IdxT index<IdxT>::size() const noexcept
{
  return rabitq_index_->get_num_vectors();
}

auto build(raft::resources const& handle,
           const cuvs::neighbors::ivf_rabitq::index_params& index_params,
           raft::device_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::index<int64_t>
{
  return cuvs::neighbors::ivf_rabitq::detail::build(handle, index_params, dataset);
}

auto build(raft::resources const& handle,
           const cuvs::neighbors::ivf_rabitq::index_params& index_params,
           raft::host_matrix_view<const float, int64_t, raft::row_major> dataset)
  -> cuvs::neighbors::ivf_rabitq::index<int64_t>
{
  return cuvs::neighbors::ivf_rabitq::detail::build(handle, index_params, dataset);
}

void search(raft::resources const& handle,
            const cuvs::neighbors::ivf_rabitq::search_params& search_params,
            cuvs::neighbors::ivf_rabitq::index<int64_t>& index,
            raft::device_matrix_view<const float, int64_t, raft::row_major> queries,
            raft::device_matrix_view<int64_t, int64_t, raft::row_major> neighbors,
            raft::device_matrix_view<float, int64_t, raft::row_major> distances)
{
  cuvs::neighbors::ivf_rabitq::detail::search(
    handle, search_params, index, queries, neighbors, distances);
}

void serialize(raft::resources const& handle,
               const std::string& filename,
               cuvs::neighbors::ivf_rabitq::index<int64_t>& index)
{
  cuvs::neighbors::ivf_rabitq::detail::serialize(handle, filename, index);
}

void deserialize(raft::resources const& handle,
                 const std::string& filename,
                 cuvs::neighbors::ivf_rabitq::index<int64_t>* index)
{
  if (!index) { RAFT_FAIL("Invalid index pointer"); }
  cuvs::neighbors::ivf_rabitq::detail::deserialize(handle, filename, index);
}

}  // namespace cuvs::neighbors::ivf_rabitq
