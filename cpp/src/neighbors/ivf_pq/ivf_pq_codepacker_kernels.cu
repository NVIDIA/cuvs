/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../detail/jit_lto_kernels/device_primitives.cuh"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace cuvs::neighbors::ivf_pq::detail {

namespace {

namespace jd = cuvs::neighbors::detail::jit_device;

constexpr uint32_t kIndexGroupSize   = 32;
constexpr uint32_t kIndexGroupVecLen = 16;

template <typename PtrT = uint8_t>
struct bitfield_ref_raw {
  PtrT* ptr;
  uint32_t offset;
  uint32_t bits;

  __device__ __forceinline__ operator uint8_t() const
  {
    const uint8_t mask = static_cast<uint8_t>((1u << bits) - 1u);
    auto pair          = static_cast<uint16_t>(ptr[0]);
    if (offset + bits > 8u) { pair |= static_cast<uint16_t>(ptr[1]) << 8; }
    return static_cast<uint8_t>((pair >> offset) & mask);
  }

  __device__ __forceinline__ bitfield_ref_raw& operator=(uint8_t code)
  {
    const uint8_t mask = static_cast<uint8_t>((1u << bits) - 1u);
    if (offset + bits > 8u) {
      auto pair = static_cast<uint16_t>(ptr[0]);
      pair |= static_cast<uint16_t>(ptr[1]) << 8;
      pair &= ~(static_cast<uint16_t>(mask) << offset);
      pair |= static_cast<uint16_t>(code) << offset;
      ptr[0] = static_cast<uint8_t>(pair & 0xFFu);
      ptr[1] = static_cast<uint8_t>(pair >> 8);
    } else {
      ptr[0] = static_cast<uint8_t>((ptr[0] & ~(mask << offset)) | (code << offset));
    }
    return *this;
  }
};

template <typename PtrT = uint8_t>
struct bitfield_view_raw {
  PtrT* raw;
  uint32_t bits;
  __device__ __forceinline__ bitfield_ref_raw<PtrT> operator[](uint32_t i) const
  {
    const uint32_t bit_offset = i * bits;
    return bitfield_ref_raw<PtrT>{raw + (bit_offset >> 3), bit_offset & 7u, bits};
  }
};

__device__ __forceinline__ uint8_t extract_code_from_chunk_raw(const uint4& chunk,
                                                               uint32_t k,
                                                               uint32_t pq_bits)
{
  const uint32_t mask    = (1u << pq_bits) - 1u;
  const uint32_t bit_off = k * pq_bits;
  const uint32_t word_ix = bit_off >> 5;
  const uint32_t bit_ix  = bit_off & 31u;
  const uint32_t lo =
    (word_ix == 0) ? chunk.x : ((word_ix == 1) ? chunk.y : ((word_ix == 2) ? chunk.z : chunk.w));
  const uint32_t hi = (word_ix == 0) ? chunk.y : ((word_ix == 1) ? chunk.z : chunk.w);
  return static_cast<uint8_t>(__funnelshift_r(lo, hi, bit_ix) & mask);
}

__device__ __forceinline__ void insert_code_into_chunk_raw(uint4& chunk,
                                                           uint32_t k,
                                                           uint8_t code,
                                                           uint32_t pq_bits)
{
  const uint32_t mask    = (1u << pq_bits) - 1u;
  const uint32_t bit_off = k * pq_bits;
  const uint32_t word_ix = bit_off >> 5;
  const uint32_t bit_ix  = bit_off & 31u;
  const uint32_t c       = static_cast<uint32_t>(code) & mask;
  const uint32_t lo_val  = c << bit_ix;
  if (word_ix == 0) {
    chunk.x |= lo_val;
  } else if (word_ix == 1) {
    chunk.y |= lo_val;
  } else if (word_ix == 2) {
    chunk.z |= lo_val;
  } else {
    chunk.w |= lo_val;
  }
  if (bit_ix > (32u - pq_bits)) {
    const uint32_t hi_val = c >> (32u - bit_ix);
    if (word_ix == 0) {
      chunk.y |= hi_val;
    } else if (word_ix == 1) {
      chunk.z |= hi_val;
    } else if (word_ix == 2) {
      chunk.w |= hi_val;
    }
  }
}

__device__ __forceinline__ size_t interleaved_chunk_offset(uint32_t group_ix,
                                                           uint32_t chunk_ix,
                                                           uint32_t ingroup_ix,
                                                           uint32_t n_chunks)
{
  return ((static_cast<size_t>(group_ix) * n_chunks + chunk_ix) * kIndexGroupSize + ingroup_ix) *
         kIndexGroupVecLen;
}

template <typename Action>
__device__ void run_on_vector_raw(const uint8_t* in_list_data,
                                  uint32_t n_chunks,
                                  uint32_t in_ix,
                                  uint32_t out_ix,
                                  uint32_t pq_dim,
                                  uint32_t pq_bits,
                                  Action action)
{
  const uint32_t group_ix   = in_ix >> 5;
  const uint32_t ingroup_ix = in_ix & 31u;
  const uint32_t chunk_size = (kIndexGroupVecLen * 8u) / pq_bits;
  for (uint32_t j = 0, i = 0; j < pq_dim; i++) {
    uint4 code_chunk = *reinterpret_cast<const uint4*>(
      in_list_data + interleaved_chunk_offset(group_ix, i, ingroup_ix, n_chunks));
#pragma unroll 1
    for (uint32_t k = 0; k < chunk_size && j < pq_dim; k++, j++) {
      action(extract_code_from_chunk_raw(code_chunk, k, pq_bits), out_ix, j);
    }
  }
}

template <typename IdxT, typename Action>
__device__ void write_vector_interleaved_raw(uint8_t* out_list_data,
                                             uint32_t n_chunks,
                                             uint32_t out_ix,
                                             IdxT in_ix,
                                             uint32_t pq_dim,
                                             uint32_t pq_bits,
                                             uint32_t subwarp_size,
                                             Action action)
{
  const uint32_t lane_id    = threadIdx.x & (subwarp_size - 1u);
  const uint32_t group_ix   = out_ix >> 5;
  const uint32_t ingroup_ix = out_ix & 31u;
  const uint32_t chunk_size = (kIndexGroupVecLen * 8u) / pq_bits;
  for (uint32_t j = 0, i = 0; j < pq_dim; i++) {
    uint4 code_chunk = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll 1
    for (uint32_t k = 0; k < chunk_size && j < pq_dim; k++, j++) {
      uint8_t code = action(in_ix, j);
      if (lane_id == 0) { insert_code_into_chunk_raw(code_chunk, k, code, pq_bits); }
    }
    if (lane_id == 0) {
      *reinterpret_cast<uint4*>(
        out_list_data + interleaved_chunk_offset(group_ix, i, ingroup_ix, n_chunks)) = code_chunk;
    }
  }
}

template <typename IdxT, typename Action>
__device__ void write_vector_flat_raw(uint8_t* out_flat_codes,
                                      uint32_t out_ix,
                                      IdxT in_ix,
                                      uint32_t pq_dim,
                                      uint32_t bytes_per_vector,
                                      uint32_t pq_bits,
                                      uint32_t subwarp_size,
                                      Action action)
{
  const uint32_t lane_id = threadIdx.x & (subwarp_size - 1u);
  uint8_t* out_vec_ptr   = out_flat_codes + static_cast<size_t>(out_ix) * bytes_per_vector;
  bitfield_view_raw<> code_view{out_vec_ptr, pq_bits};
  for (uint32_t j = 0; j < pq_dim; j++) {
    uint8_t code = action(in_ix, j);
    if (lane_id == 0) { code_view[j] = code; }
  }
}

__device__ __forceinline__ uint8_t encode_pq_subspace_raw(const float* pq_centers,
                                                          uint32_t partition_ix,
                                                          const float* query_subvec,
                                                          uint32_t pq_len,
                                                          uint32_t pq_bits,
                                                          uint32_t subwarp_size,
                                                          uint32_t subwarp_mask)
{
  const uint32_t pq_book_size = 1u << pq_bits;
  const uint32_t lane_id      = threadIdx.x & (subwarp_size - 1u);
  float min_dist              = jd::upper_bound<float>();
  uint8_t code                = 0;
  const float* book = pq_centers + static_cast<size_t>(partition_ix) * pq_len * pq_book_size;

  for (uint32_t l = lane_id; l < pq_book_size; l += subwarp_size) {
    float dist = 0.0f;
    for (uint32_t k = 0; k < pq_len; k++) {
      float t = query_subvec[k] - book[static_cast<size_t>(k) * pq_book_size + l];
      dist += t * t;
    }
    if (min_dist > dist) {
      min_dist = dist;
      code     = static_cast<uint8_t>(l);
    }
  }
  for (uint32_t offset = subwarp_size >> 1; offset > 0; offset >>= 1) {
    const float other_dist = __shfl_xor_sync(subwarp_mask, min_dist, offset);
    const uint32_t other_c = __shfl_xor_sync(subwarp_mask, static_cast<uint32_t>(code), offset);
    if (other_dist < min_dist) {
      min_dist = other_dist;
      code     = static_cast<uint8_t>(other_c);
    }
  }
  return code;
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void reconstruct_list_data_raw_kernel(const float* pq_centers,
                                        const float* centers_rot,
                                        const uint8_t* in_list_data,
                                        uint32_t n_chunks,
                                        float* out_vectors,
                                        uint32_t offset,
                                        const uint32_t* indices,
                                        uint32_t n_rows,
                                        uint32_t pq_dim,
                                        uint32_t pq_len,
                                        uint32_t pq_bits,
                                        uint32_t label,
                                        bool per_cluster)
{
  const uint32_t pq_book_size = 1u << pq_bits;
  const uint32_t rot_dim      = pq_dim * pq_len;
  const float* center_row     = centers_rot + static_cast<size_t>(label) * rot_dim;

  auto reconstruct_action = [=] __device__(uint8_t code, uint32_t i, uint32_t j) {
    const uint32_t partition_ix = per_cluster ? label : j;
    const float* book = pq_centers + static_cast<size_t>(partition_ix) * pq_len * pq_book_size;
    float* out_row    = out_vectors + static_cast<size_t>(i) * rot_dim + j * pq_len;
    const float* csub = center_row + j * pq_len;
    for (uint32_t k = 0; k < pq_len; k++) {
      out_row[k] = book[static_cast<size_t>(k) * pq_book_size + code] + csub[k];
    }
  };

  for (uint32_t ix = threadIdx.x + blockDim.x * blockIdx.x; ix < n_rows;
       ix += blockDim.x * gridDim.x) {
    const uint32_t src_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    run_on_vector_raw(in_list_data, n_chunks, src_ix, ix, pq_dim, pq_bits, reconstruct_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void encode_list_data_interleaved_raw_kernel(const float* pq_centers,
                                               const float* in_vectors,
                                               uint8_t* out_list_data,
                                               uint32_t n_chunks,
                                               uint32_t offset,
                                               const uint32_t* indices,
                                               uint32_t n_rows,
                                               uint32_t pq_dim,
                                               uint32_t pq_len,
                                               uint32_t pq_bits,
                                               uint32_t label,
                                               bool per_cluster)
{
  const uint32_t subwarp_size = (pq_bits == 4u) ? 16u : 32u;
  const uint32_t subwarp_mask =
    (subwarp_size == 32u) ? 0xFFFFFFFFu : (0xFFFFu << (threadIdx.x & 16u));
  const uint32_t rot_dim = pq_dim * pq_len;
  auto encode_action     = [=] __device__(uint32_t i, uint32_t j) -> uint8_t {
    const uint32_t partition_ix = per_cluster ? label : j;
    const float* in_sub         = in_vectors + static_cast<size_t>(i) * rot_dim + j * pq_len;
    return encode_pq_subspace_raw(
      pq_centers, partition_ix, in_sub, pq_len, pq_bits, subwarp_size, subwarp_mask);
  };
  const uint32_t stride = (blockDim.x / subwarp_size) * gridDim.x;
  uint32_t ix           = (threadIdx.x + blockDim.x * blockIdx.x) / subwarp_size;
  for (; ix < n_rows; ix += stride) {
    const uint32_t dst_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    write_vector_interleaved_raw(
      out_list_data, n_chunks, dst_ix, ix, pq_dim, pq_bits, subwarp_size, encode_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void encode_list_data_flat_raw_kernel(const float* pq_centers,
                                        const float* in_vectors,
                                        uint8_t* out_flat_codes,
                                        uint32_t offset,
                                        const uint32_t* indices,
                                        uint32_t n_rows,
                                        uint32_t pq_dim,
                                        uint32_t pq_len,
                                        uint32_t bytes_per_vector,
                                        uint32_t pq_bits,
                                        uint32_t label,
                                        bool per_cluster)
{
  const uint32_t subwarp_size = (pq_bits == 4u) ? 16u : 32u;
  const uint32_t subwarp_mask =
    (subwarp_size == 32u) ? 0xFFFFFFFFu : (0xFFFFu << (threadIdx.x & 16u));
  const uint32_t rot_dim = pq_dim * pq_len;
  auto encode_action     = [=] __device__(uint32_t i, uint32_t j) -> uint8_t {
    const uint32_t partition_ix = per_cluster ? label : j;
    const float* in_sub         = in_vectors + static_cast<size_t>(i) * rot_dim + j * pq_len;
    return encode_pq_subspace_raw(
      pq_centers, partition_ix, in_sub, pq_len, pq_bits, subwarp_size, subwarp_mask);
  };
  const uint32_t stride = (blockDim.x / subwarp_size) * gridDim.x;
  uint32_t ix           = (threadIdx.x + blockDim.x * blockIdx.x) / subwarp_size;
  for (; ix < n_rows; ix += stride) {
    const uint32_t dst_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    write_vector_flat_raw(
      out_flat_codes, dst_ix, ix, pq_dim, bytes_per_vector, pq_bits, subwarp_size, encode_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void transform_codes_i64_raw_kernel(const float* dataset,
                                      const float* pq_centers,
                                      const uint32_t* labels,
                                      uint8_t* out_codes,
                                      int64_t n_rows,
                                      uint32_t pq_dim,
                                      uint32_t pq_len,
                                      int64_t out_codes_stride,
                                      uint32_t pq_bits,
                                      bool per_cluster)
{
  const uint32_t subwarp_shift = (pq_bits == 4u) ? 4u : 5u;
  const uint32_t subwarp_size  = 1u << subwarp_shift;
  const uint32_t subwarp_mask =
    (subwarp_size == 32u) ? 0xFFFFFFFFu : (0xFFFFu << (threadIdx.x & 16u));
  const uint32_t lane_id = threadIdx.x & (subwarp_size - 1u);
  const int64_t row_ix =
    (static_cast<int64_t>(threadIdx.x) + static_cast<int64_t>(BlockSize) * blockIdx.x) >>
    subwarp_shift;
  if (row_ix >= n_rows) { return; }

  const uint32_t cluster_ix = labels[row_ix];
  const float* row_ptr      = dataset + static_cast<size_t>(row_ix) * pq_dim * pq_len;
  bitfield_view_raw<> code_view{out_codes + static_cast<size_t>(row_ix) * out_codes_stride,
                                pq_bits};

  for (uint32_t j = 0; j < pq_dim; j++) {
    const uint32_t partition_ix = per_cluster ? cluster_ix : j;
    const uint8_t code          = encode_pq_subspace_raw(
      pq_centers, partition_ix, row_ptr + j * pq_len, pq_len, pq_bits, subwarp_size, subwarp_mask);
    if (lane_id == 0) { code_view[j] = code; }
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void unpack_list_data_raw_kernel(const uint8_t* in_list_data,
                                   uint32_t n_chunks,
                                   uint8_t* out_codes,
                                   uint32_t offset,
                                   const uint32_t* indices,
                                   uint32_t n_rows,
                                   uint32_t pq_dim,
                                   uint32_t pq_bits)
{
  auto unpack_action = [out_codes, pq_dim] __device__(uint8_t code, uint32_t i, uint32_t j) {
    out_codes[static_cast<size_t>(i) * pq_dim + j] = code;
  };
  for (uint32_t ix = threadIdx.x + blockDim.x * blockIdx.x; ix < n_rows;
       ix += blockDim.x * gridDim.x) {
    const uint32_t src_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    run_on_vector_raw(in_list_data, n_chunks, src_ix, ix, pq_dim, pq_bits, unpack_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__ void pack_list_data_raw_kernel(const uint8_t* in_codes,
                                                                       uint8_t* out_list_data,
                                                                       uint32_t n_chunks,
                                                                       uint32_t offset,
                                                                       const uint32_t* indices,
                                                                       uint32_t n_rows,
                                                                       uint32_t pq_dim,
                                                                       uint32_t pq_bits)
{
  auto pack_action = [in_codes, pq_dim] __device__(uint32_t i, uint32_t j) -> uint8_t {
    return in_codes[static_cast<size_t>(i) * pq_dim + j];
  };
  for (uint32_t ix = threadIdx.x + blockDim.x * blockIdx.x; ix < n_rows;
       ix += blockDim.x * gridDim.x) {
    const uint32_t dst_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    write_vector_interleaved_raw(
      out_list_data, n_chunks, dst_ix, ix, pq_dim, pq_bits, 1u, pack_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void unpack_contiguous_list_data_raw_kernel(const uint8_t* in_list_data,
                                              uint32_t n_chunks,
                                              uint8_t* out_codes,
                                              uint32_t n_rows,
                                              uint32_t pq_dim,
                                              uint32_t bytes_per_vector,
                                              uint32_t offset,
                                              const uint32_t* indices,
                                              uint32_t pq_bits)
{
  for (uint32_t ix = threadIdx.x + blockDim.x * blockIdx.x; ix < n_rows;
       ix += blockDim.x * gridDim.x) {
    const uint32_t src_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    bitfield_view_raw<> out_view{out_codes + static_cast<size_t>(ix) * bytes_per_vector, pq_bits};
    auto unpack_action = [&out_view] __device__(uint8_t code, uint32_t, uint32_t j) {
      out_view[j] = code;
    };
    run_on_vector_raw(in_list_data, n_chunks, src_ix, ix, pq_dim, pq_bits, unpack_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void pack_contiguous_list_data_raw_kernel(const uint8_t* in_codes,
                                            uint8_t* out_list_data,
                                            uint32_t n_chunks,
                                            uint32_t n_rows,
                                            uint32_t pq_dim,
                                            uint32_t bytes_per_vector,
                                            uint32_t offset,
                                            const uint32_t* indices,
                                            uint32_t pq_bits)
{
  for (uint32_t ix = threadIdx.x + blockDim.x * blockIdx.x; ix < n_rows;
       ix += blockDim.x * gridDim.x) {
    const uint32_t dst_ix = (indices != nullptr) ? indices[ix] : (offset + ix);
    bitfield_view_raw<const uint8_t> in_view{in_codes + static_cast<size_t>(ix) * bytes_per_vector,
                                             pq_bits};
    auto pack_action = [&in_view] __device__(uint32_t, uint32_t j) -> uint8_t {
      return in_view[j];
    };
    write_vector_interleaved_raw(
      out_list_data, n_chunks, dst_ix, ix, pq_dim, pq_bits, 1u, pack_action);
  }
}

template <uint32_t BlockSize>
__launch_bounds__(BlockSize) __global__
  void process_and_fill_codes_i64_raw_kernel(const float* new_data,
                                             int64_t n_rows,
                                             uint32_t pq_dim,
                                             uint32_t pq_len,
                                             int64_t src_offset,
                                             const int64_t* src_indices,
                                             const uint32_t* new_labels,
                                             const uint32_t* list_sizes,
                                             int64_t* const* inds_ptrs,
                                             uint8_t* const* data_ptrs,
                                             const float* pq_centers,
                                             uint32_t pq_bits,
                                             bool per_cluster,
                                             bool is_flat)
{
  const uint32_t subwarp_shift = (pq_bits == 4u) ? 4u : 5u;
  const uint32_t subwarp_size  = 1u << subwarp_shift;
  const uint32_t subwarp_mask =
    (subwarp_size == 32u) ? 0xFFFFFFFFu : (0xFFFFu << (threadIdx.x & 16u));
  const uint32_t chunk_size = (kIndexGroupVecLen * 8u) / pq_bits;
  const uint32_t n_chunks   = (pq_dim + chunk_size - 1u) / chunk_size;
  const uint32_t lane_id    = threadIdx.x & (subwarp_size - 1u);
  const uint32_t lane_base  = (threadIdx.x & 31u) & ~(subwarp_size - 1u);
  const int64_t row_ix =
    static_cast<int64_t>(threadIdx.x + blockDim.x * blockIdx.x) >> subwarp_shift;
  if (row_ix >= n_rows) { return; }

  const uint32_t cluster_ix = new_labels[row_ix];
  uint32_t out_ix           = 0;
  if (lane_id == 0) { out_ix = atomicAdd(const_cast<uint32_t*>(list_sizes) + cluster_ix, 1u); }
  out_ix = __shfl_sync(subwarp_mask, out_ix, lane_base);

  if (lane_id == 0) {
    inds_ptrs[cluster_ix][out_ix] =
      (src_indices != nullptr) ? src_indices[row_ix] : (src_offset + row_ix);
  }

  const float* row_ptr = new_data + static_cast<size_t>(row_ix) * pq_dim * pq_len;
  auto encode_action   = [=] __device__(int64_t, uint32_t j) -> uint8_t {
    const uint32_t partition_ix = per_cluster ? cluster_ix : j;
    return encode_pq_subspace_raw(
      pq_centers, partition_ix, row_ptr + j * pq_len, pq_len, pq_bits, subwarp_size, subwarp_mask);
  };

  if (is_flat) {
    const uint32_t bytes_per_vector = (pq_dim * pq_bits + 7u) / 8u;
    write_vector_flat_raw(data_ptrs[cluster_ix],
                          out_ix,
                          row_ix,
                          pq_dim,
                          bytes_per_vector,
                          pq_bits,
                          subwarp_size,
                          encode_action);
  } else {
    write_vector_interleaved_raw(data_ptrs[cluster_ix],
                                 n_chunks,
                                 out_ix,
                                 row_ix,
                                 pq_dim,
                                 pq_bits,
                                 subwarp_size,
                                 encode_action);
  }
}

inline bool valid_pq_bits(uint32_t pq_bits) { return pq_bits >= 4u && pq_bits <= 8u; }

inline uint32_t subwarp_for_pq_bits(uint32_t pq_bits) { return (pq_bits == 4u) ? 16u : 32u; }

}  // namespace

cudaError_t launch_reconstruct_list_data_raw(cudaStream_t stream,
                                             uint32_t pq_bits,
                                             const float* pq_centers,
                                             const float* centers_rot,
                                             const uint8_t* in_list_data,
                                             uint32_t n_chunks,
                                             float* out_vectors,
                                             uint32_t offset,
                                             const uint32_t* indices,
                                             uint32_t n_rows,
                                             uint32_t pq_dim,
                                             uint32_t pq_len,
                                             uint32_t label,
                                             bool per_cluster)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = (n_rows + kBlock - 1u) / kBlock;
  reconstruct_list_data_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(pq_centers,
                                                                        centers_rot,
                                                                        in_list_data,
                                                                        n_chunks,
                                                                        out_vectors,
                                                                        offset,
                                                                        indices,
                                                                        n_rows,
                                                                        pq_dim,
                                                                        pq_len,
                                                                        pq_bits,
                                                                        label,
                                                                        per_cluster);
  return cudaPeekAtLastError();
}

cudaError_t launch_encode_list_data_interleaved_raw(cudaStream_t stream,
                                                    uint32_t pq_bits,
                                                    const float* pq_centers,
                                                    const float* in_vectors,
                                                    uint8_t* out_list_data,
                                                    uint32_t n_chunks,
                                                    uint32_t offset,
                                                    const uint32_t* indices,
                                                    uint32_t n_rows,
                                                    uint32_t pq_dim,
                                                    uint32_t pq_len,
                                                    uint32_t label,
                                                    bool per_cluster)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t subwarp    = subwarp_for_pq_bits(pq_bits);
  const uint32_t grid       = (n_rows * subwarp + kBlock - 1u) / kBlock;
  encode_list_data_interleaved_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(pq_centers,
                                                                               in_vectors,
                                                                               out_list_data,
                                                                               n_chunks,
                                                                               offset,
                                                                               indices,
                                                                               n_rows,
                                                                               pq_dim,
                                                                               pq_len,
                                                                               pq_bits,
                                                                               label,
                                                                               per_cluster);
  return cudaPeekAtLastError();
}

cudaError_t launch_encode_list_data_flat_raw(cudaStream_t stream,
                                             uint32_t pq_bits,
                                             const float* pq_centers,
                                             const float* in_vectors,
                                             uint8_t* out_flat_codes,
                                             uint32_t offset,
                                             const uint32_t* indices,
                                             uint32_t n_rows,
                                             uint32_t pq_dim,
                                             uint32_t pq_len,
                                             uint32_t bytes_per_vector,
                                             uint32_t label,
                                             bool per_cluster)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t subwarp    = subwarp_for_pq_bits(pq_bits);
  const uint32_t grid       = (n_rows * subwarp + kBlock - 1u) / kBlock;
  encode_list_data_flat_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(pq_centers,
                                                                        in_vectors,
                                                                        out_flat_codes,
                                                                        offset,
                                                                        indices,
                                                                        n_rows,
                                                                        pq_dim,
                                                                        pq_len,
                                                                        bytes_per_vector,
                                                                        pq_bits,
                                                                        label,
                                                                        per_cluster);
  return cudaPeekAtLastError();
}

cudaError_t launch_transform_codes_i64_raw(cudaStream_t stream,
                                           uint32_t pq_bits,
                                           const float* dataset,
                                           const float* pq_centers,
                                           const uint32_t* labels,
                                           uint8_t* out_codes,
                                           int64_t n_rows,
                                           uint32_t pq_dim,
                                           uint32_t pq_len,
                                           int64_t out_codes_stride,
                                           bool per_cluster)
{
  if (n_rows <= 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t subwarp    = subwarp_for_pq_bits(pq_bits);
  const uint32_t grid =
    static_cast<uint32_t>((static_cast<uint64_t>(n_rows) * subwarp + kBlock - 1u) / kBlock);
  transform_codes_i64_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(dataset,
                                                                      pq_centers,
                                                                      labels,
                                                                      out_codes,
                                                                      n_rows,
                                                                      pq_dim,
                                                                      pq_len,
                                                                      out_codes_stride,
                                                                      pq_bits,
                                                                      per_cluster);
  return cudaPeekAtLastError();
}

cudaError_t launch_unpack_list_data_raw(cudaStream_t stream,
                                        uint32_t pq_bits,
                                        const uint8_t* in_list_data,
                                        uint32_t n_chunks,
                                        uint8_t* out_codes,
                                        uint32_t offset,
                                        const uint32_t* indices,
                                        uint32_t n_rows,
                                        uint32_t pq_dim)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = (n_rows + kBlock - 1u) / kBlock;
  unpack_list_data_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
    in_list_data, n_chunks, out_codes, offset, indices, n_rows, pq_dim, pq_bits);
  return cudaPeekAtLastError();
}

cudaError_t launch_pack_list_data_raw(cudaStream_t stream,
                                      uint32_t pq_bits,
                                      const uint8_t* in_codes,
                                      uint8_t* out_list_data,
                                      uint32_t n_chunks,
                                      uint32_t offset,
                                      const uint32_t* indices,
                                      uint32_t n_rows,
                                      uint32_t pq_dim)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = (n_rows + kBlock - 1u) / kBlock;
  pack_list_data_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
    in_codes, out_list_data, n_chunks, offset, indices, n_rows, pq_dim, pq_bits);
  return cudaPeekAtLastError();
}

cudaError_t launch_unpack_contiguous_list_data_raw(cudaStream_t stream,
                                                   uint32_t pq_bits,
                                                   const uint8_t* in_list_data,
                                                   uint32_t n_chunks,
                                                   uint8_t* out_codes,
                                                   uint32_t n_rows,
                                                   uint32_t pq_dim,
                                                   uint32_t bytes_per_vector,
                                                   uint32_t offset,
                                                   const uint32_t* indices)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = (n_rows + kBlock - 1u) / kBlock;
  unpack_contiguous_list_data_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
    in_list_data, n_chunks, out_codes, n_rows, pq_dim, bytes_per_vector, offset, indices, pq_bits);
  return cudaPeekAtLastError();
}

cudaError_t launch_pack_contiguous_list_data_raw(cudaStream_t stream,
                                                 uint32_t pq_bits,
                                                 const uint8_t* in_codes,
                                                 uint8_t* out_list_data,
                                                 uint32_t n_chunks,
                                                 uint32_t n_rows,
                                                 uint32_t pq_dim,
                                                 uint32_t bytes_per_vector,
                                                 uint32_t offset,
                                                 const uint32_t* indices)
{
  if (n_rows == 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t grid       = (n_rows + kBlock - 1u) / kBlock;
  pack_contiguous_list_data_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(
    in_codes, out_list_data, n_chunks, n_rows, pq_dim, bytes_per_vector, offset, indices, pq_bits);
  return cudaPeekAtLastError();
}

cudaError_t launch_process_and_fill_codes_i64_raw(cudaStream_t stream,
                                                  uint32_t pq_bits,
                                                  const float* new_data,
                                                  int64_t n_rows,
                                                  uint32_t pq_dim,
                                                  uint32_t pq_len,
                                                  int64_t src_offset,
                                                  const int64_t* src_indices,
                                                  const uint32_t* new_labels,
                                                  const uint32_t* list_sizes,
                                                  int64_t* const* inds_ptrs,
                                                  uint8_t* const* data_ptrs,
                                                  const float* pq_centers,
                                                  bool per_cluster,
                                                  bool is_flat)
{
  if (n_rows <= 0) { return cudaSuccess; }
  if (!valid_pq_bits(pq_bits)) { return cudaErrorInvalidValue; }
  constexpr uint32_t kBlock = 256;
  const uint32_t subwarp    = subwarp_for_pq_bits(pq_bits);
  const uint32_t grid =
    static_cast<uint32_t>((static_cast<uint64_t>(n_rows) * subwarp + kBlock - 1u) / kBlock);
  process_and_fill_codes_i64_raw_kernel<kBlock><<<grid, kBlock, 0, stream>>>(new_data,
                                                                             n_rows,
                                                                             pq_dim,
                                                                             pq_len,
                                                                             src_offset,
                                                                             src_indices,
                                                                             new_labels,
                                                                             list_sizes,
                                                                             inds_ptrs,
                                                                             data_ptrs,
                                                                             pq_centers,
                                                                             pq_bits,
                                                                             per_cluster,
                                                                             is_flat);
  return cudaPeekAtLastError();
}

}  // namespace cuvs::neighbors::ivf_pq::detail
