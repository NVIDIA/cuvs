/*
 * SPDX-FileCopyrightText: Copyright (c) 2023-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "dataset_descriptor_base.hpp"
#include "device_utils.hpp"
#ifndef CUVS_CAGRA_SKIP_FP8
#include "packed_type.hpp"
#endif

#ifdef CUVS_CAGRA_JIT_LTO_STANDALONE
#include <cuvs/core/export.hpp>
namespace CUVS_EXPORT cuvs {
namespace neighbors {
namespace cagra {
enum class internal_dtype { F16 = 0, E5M2 = 1 };
}  // namespace cagra
}  // namespace neighbors
}  // namespace CUVS_EXPORT cuvs
#else
#include <cuvs/neighbors/cagra_params.hpp>
#endif
#include "../jit_lto_kernels/device_primitives.cuh"

#include <cstdint>
#include <type_traits>

namespace cuvs::neighbors::cagra::detail {

template <uint32_t TeamSize,
          uint32_t DatasetBlockDim,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename QueryT>
struct standard_dataset_descriptor_t : public dataset_descriptor_base_t<DataT, IndexT, DistanceT> {
  using base_type = dataset_descriptor_base_t<DataT, IndexT, DistanceT>;
  using QUERY_T   = QueryT;
  using base_type::args;
  using base_type::smem_ws_size_in_bytes;
  using typename base_type::args_t;
  using typename base_type::DATA_T;
  using typename base_type::DISTANCE_T;
  using typename base_type::INDEX_T;
  using typename base_type::LOAD_T;
  static_assert(TeamSize > 0 && (TeamSize & (TeamSize - 1)) == 0,
                "TeamSize must be a power of two");
  constexpr static inline auto kTeamSize        = TeamSize;
  constexpr static inline auto kDatasetBlockDim = DatasetBlockDim;

  static constexpr RAFT_INLINE_FUNCTION auto ptr(const args_t& args) noexcept
    -> const DATA_T* const&
  {
    return (const DATA_T* const&)(args.extra_ptr1);
  }
  static constexpr RAFT_INLINE_FUNCTION auto ptr(args_t& args) noexcept -> const DATA_T*&
  {
    return (const DATA_T*&)(args.extra_ptr1);
  }

  static constexpr RAFT_INLINE_FUNCTION auto dataset_norms_ptr(const args_t& args) noexcept
    -> const DISTANCE_T* const&
  {
    return (const DISTANCE_T* const&)(args.extra_ptr2);
  }
  static constexpr RAFT_INLINE_FUNCTION auto dataset_norms_ptr(args_t& args) noexcept
    -> const DISTANCE_T*&
  {
    return (const DISTANCE_T*&)(args.extra_ptr2);
  }

  static constexpr RAFT_INLINE_FUNCTION auto ld(const args_t& args) noexcept -> const uint32_t&
  {
    return args.extra_word1;
  }
  static constexpr RAFT_INLINE_FUNCTION auto ld(args_t& args) noexcept -> uint32_t&
  {
    return args.extra_word1;
  }

  _RAFT_HOST_DEVICE standard_dataset_descriptor_t(const DATA_T* ptr,
                                                  INDEX_T size,
                                                  uint32_t dim,
                                                  uint32_t ld,
                                                  const DISTANCE_T* dataset_norms = nullptr)
    : base_type(size,
                dim,
                cuvs::neighbors::detail::jit_device::Pow2<TeamSize>::Log2,
                get_smem_ws_size_in_bytes(dim))
  {
    standard_dataset_descriptor_t::ptr(args)               = ptr;
    standard_dataset_descriptor_t::ld(args)                = ld;
    standard_dataset_descriptor_t::dataset_norms_ptr(args) = dataset_norms;
    static_assert(sizeof(*this) == sizeof(base_type));
    static_assert(alignof(standard_dataset_descriptor_t) == alignof(base_type));
  }

  // Public static method to compute smem size without constructing descriptor
  RAFT_INLINE_FUNCTION constexpr static auto get_smem_ws_size_in_bytes(uint32_t dim) -> uint32_t
  {
    return sizeof(standard_dataset_descriptor_t) +
           cuvs::neighbors::detail::jit_device::round_up_safe<uint32_t>(dim, DatasetBlockDim) *
             sizeof(QUERY_T);
  }
};

template <uint32_t PQ_LEN, cuvs::neighbors::cagra::internal_dtype SmemDType, class Enable = void>
struct vpq_smem_value_config;

template <uint32_t PQ_LEN, cuvs::neighbors::cagra::internal_dtype SmemDType>
struct vpq_smem_value_config<
  PQ_LEN,
  SmemDType,
  std::enable_if_t<PQ_LEN == 2 || SmemDType == cuvs::neighbors::cagra::internal_dtype::F16>> {
  using smem_val_pack_t                         = half2;
  using smem_val_t                              = half;
  using smem_val_pack_uint_t                    = uint32_t;
  static constexpr uint32_t num_packed_elements = 2;
};

#ifndef CUVS_CAGRA_SKIP_FP8
template <uint32_t PQ_LEN>
struct vpq_smem_value_config<PQ_LEN,
                             cuvs::neighbors::cagra::internal_dtype::E5M2,
                             std::enable_if_t<PQ_LEN == 4 || PQ_LEN == 8>> {
  using smem_val_pack_t                         = device::fp8xN<PQ_LEN, 5>;
  using smem_val_t                              = typename smem_val_pack_t::unit_t;
  using smem_val_pack_uint_t                    = typename smem_val_pack_t::uint_t;
  static constexpr uint32_t num_packed_elements = smem_val_pack_t::num_elements;
};
#endif

template <uint32_t TeamSize,
          uint32_t DatasetBlockDim,
          uint32_t PQ_BITS,
          uint32_t PQ_LEN,
          typename CodebookT,
          typename DataT,
          typename IndexT,
          typename DistanceT,
          typename QueryT,
          cuvs::neighbors::cagra::internal_dtype SmemDType>
struct cagra_q_dataset_descriptor_t : public dataset_descriptor_base_t<DataT, IndexT, DistanceT> {
  using base_type   = dataset_descriptor_base_t<DataT, IndexT, DistanceT>;
  using CODE_BOOK_T = CodebookT;
  using QUERY_T     = QueryT;
  using base_type::args;
  using base_type::extra_ptr3;
  using typename base_type::args_t;
  using typename base_type::DATA_T;
  using typename base_type::DISTANCE_T;
  using typename base_type::INDEX_T;
  using typename base_type::LOAD_T;
  static_assert(TeamSize > 0 && (TeamSize & (TeamSize - 1)) == 0,
                "TeamSize must be a power of two");
  constexpr static inline auto kTeamSize        = TeamSize;
  constexpr static inline auto kDatasetBlockDim = DatasetBlockDim;
  constexpr static inline auto kPqBits          = PQ_BITS;
  constexpr static inline auto kPqLen           = PQ_LEN;
  constexpr static inline auto kSmemDType       = SmemDType;

  static_assert(std::is_same_v<CODE_BOOK_T, half>, "Only CODE_BOOK_T = `half` is supported now");

  RAFT_INLINE_FUNCTION static constexpr auto encoded_dataset_ptr(args_t& args) noexcept
    -> const uint8_t*&
  {
    return (const uint8_t*&)args.extra_ptr1;
  }
  RAFT_INLINE_FUNCTION static constexpr auto vq_code_book_ptr(args_t& args) noexcept
    -> const CODE_BOOK_T*&
  {
    return (const CODE_BOOK_T*&)args.extra_ptr2;
  }
  RAFT_INLINE_FUNCTION constexpr auto pq_code_book_ptr() noexcept -> const CODE_BOOK_T*&
  {
    return (const CODE_BOOK_T*&)extra_ptr3;
  }
  RAFT_INLINE_FUNCTION static constexpr auto encoded_dataset_dim(args_t& args) noexcept -> uint32_t&
  {
    return args.extra_word1;
  }

  RAFT_INLINE_FUNCTION static constexpr auto encoded_dataset_ptr(const args_t& args) noexcept
    -> const uint8_t* const&
  {
    return (const uint8_t*&)args.extra_ptr1;
  }
  RAFT_INLINE_FUNCTION static constexpr auto vq_code_book_ptr(const args_t& args) noexcept
    -> const CODE_BOOK_T* const&
  {
    return (const CODE_BOOK_T*&)args.extra_ptr2;
  }
  RAFT_INLINE_FUNCTION constexpr auto pq_code_book_ptr() const noexcept -> const CODE_BOOK_T* const&
  {
    return (const CODE_BOOK_T*&)extra_ptr3;
  }
  RAFT_INLINE_FUNCTION static constexpr auto encoded_dataset_dim(const args_t& args) noexcept
    -> const uint32_t&
  {
    return args.extra_word1;
  }

  using smem_val_config = vpq_smem_value_config<PQ_LEN, SmemDType>;

  static constexpr std::uint32_t kSMemCodeBookSizeInBytes =
    (1 << PQ_BITS) * PQ_LEN * sizeof(typename smem_val_config::smem_val_pack_uint_t) /
    smem_val_config::num_packed_elements;

  _RAFT_HOST_DEVICE cagra_q_dataset_descriptor_t(const std::uint8_t* encoded_dataset_ptr,
                                                 std::uint32_t encoded_dataset_dim,
                                                 const CODE_BOOK_T* vq_code_book_ptr,
                                                 const CODE_BOOK_T* pq_code_book_ptr,
                                                 IndexT size,
                                                 std::uint32_t dim)
    : base_type(size,
                dim,
                cuvs::neighbors::detail::jit_device::Pow2<TeamSize>::Log2,
                get_smem_ws_size_in_bytes(dim))
  {
    cagra_q_dataset_descriptor_t::encoded_dataset_ptr(args) = encoded_dataset_ptr;
    cagra_q_dataset_descriptor_t::vq_code_book_ptr(args)    = vq_code_book_ptr;
    this->pq_code_book_ptr()                                = pq_code_book_ptr;
    cagra_q_dataset_descriptor_t::encoded_dataset_dim(args) = encoded_dataset_dim;
    static_assert(sizeof(*this) == sizeof(base_type));
    static_assert(alignof(cagra_q_dataset_descriptor_t) == alignof(base_type));
  }

  // Public static method to compute smem size without constructing descriptor
  RAFT_INLINE_FUNCTION constexpr static auto get_smem_ws_size_in_bytes(uint32_t dim) -> uint32_t
  {
    /* SMEM workspace layout:
      1. The descriptor itself
      2. Codebook (kSMemCodeBookSizeInBytes bytes)
      3. Queries (smem_query_buffer_length elems)
    */
    return sizeof(cagra_q_dataset_descriptor_t) + kSMemCodeBookSizeInBytes +
           cuvs::neighbors::detail::jit_device::round_up_safe<uint32_t>(dim, DatasetBlockDim) *
             sizeof(typename smem_val_config::smem_val_pack_uint_t) /
             smem_val_config::num_packed_elements;
  }

 private:
};

}  // namespace cuvs::neighbors::cagra::detail
