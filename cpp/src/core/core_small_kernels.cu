/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../neighbors/detail/cagra/cagra_filter_payload.hpp"
#include "../neighbors/detail/sample_filter_data.cuh"
#include "detail/shared_primitives.hpp"
#include "nvtx.hpp"

#include <cuvs/core/bitset.hpp>
#include <cuvs/core/bloom_filter.hpp>
#include <cuvs/core/roaring_allowlist.hpp>

#include <cuco/bloom_filter.cuh>
#include <cuco/bloom_filter_policy.cuh>
#include <cuco/roaring_bitmap.cuh>

#include <raft/core/bitset.cuh>
#include <raft/core/copy.cuh>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/dry_run_flag.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_scalar.hpp>
#include <rmm/device_uvector.hpp>
#include <rmm/mr/polymorphic_allocator.hpp>

#include <cub/device/device_select.cuh>
#include <cuda/iterator>
#include <cuda/std/cstddef>
#include <cuda/stream>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

// ---------------------------------------------------------------------------
// 1. Explicit instantiations of raft::core::bitset and bitset helpers
// ---------------------------------------------------------------------------

template struct raft::core::bitset<uint8_t, uint32_t>;
template struct raft::core::bitset<uint16_t, uint32_t>;
template struct raft::core::bitset<uint32_t, uint32_t>;
template struct raft::core::bitset<uint32_t, int64_t>;
template struct raft::core::bitset<uint64_t, int64_t>;

namespace cuvs::core::detail {

int64_t bitset_count(raft::resources const& handle, cuvs::core::bitset_view<uint32_t, int64_t> view)
{
  return view.count(handle);
}

void bitset_extract_indices(raft::resources const& handle,
                            cuvs::core::bitset_view<uint32_t, int64_t> view,
                            int64_t n_elements,
                            int64_t* out_indices)
{
  if (n_elements <= 0) { return; }
  auto stream       = raft::resource::get_cuda_stream(handle);
  auto mr           = raft::resource::get_workspace_resource_ref(handle);
  auto pred         = [view] __device__(int64_t i) -> bool { return view.test(i); };
  auto in_it        = cuda::counting_iterator<int64_t>{0};
  size_t temp_bytes = 0;
  RAFT_CUDA_TRY(cub::DeviceSelect::If(nullptr,
                                      temp_bytes,
                                      in_it,
                                      out_indices,
                                      static_cast<int64_t*>(nullptr),
                                      n_elements,
                                      pred,
                                      stream.get()));
  rmm::device_uvector<char> temp_storage(temp_bytes, stream, mr);
  rmm::device_scalar<int64_t> num_selected(stream, mr);
  if (raft::resource::get_dry_run_flag(handle)) { return; }
  RAFT_CUDA_TRY(cub::DeviceSelect::If(temp_storage.data(),
                                      temp_bytes,
                                      in_it,
                                      out_indices,
                                      num_selected.data(),
                                      n_elements,
                                      pred,
                                      stream.get()));
}

}  // namespace cuvs::core::detail

// ---------------------------------------------------------------------------
// 2. Bloom filter (real cuco::bloom_filter)
// ---------------------------------------------------------------------------

namespace cuvs::core {

namespace {

using default_filter_policy = cuco::bloom_filter_policy<bloom_filter::key_type>;

constexpr auto kPatternBits   = default_filter_policy::pattern_bits;
constexpr auto kWordsPerBlock = default_filter_policy::words_per_block;
constexpr auto kBitsPerWord =
  std::numeric_limits<typename default_filter_policy::word_type>::digits;

static_assert(kPatternBits == kWordsPerBlock,
              "Bloom FPR sizing assumes the default policy sets one bit in each word.");

long double expected_false_positive_rate(std::size_t num_insertions, std::size_t num_blocks)
{
  if (num_insertions == 0) { return 0.0L; }

  auto const block_probability = 1.0L / static_cast<long double>(num_blocks);
  auto const bit_miss_probability =
    static_cast<long double>(kBitsPerWord - 1) / static_cast<long double>(kBitsPerWord);

  long double result               = 0.0L;
  long double binomial_coefficient = 1.0L;
  for (std::uint32_t j = 0; j <= kPatternBits; ++j) {
    if (j > 0) {
      binomial_coefficient *=
        static_cast<long double>(kPatternBits - j + 1) / static_cast<long double>(j);
    }
    auto const avoids_selected_bits = std::pow(bit_miss_probability, j);
    auto const insertion_misses     = 1.0L - block_probability * (1.0L - avoids_selected_bits);
    auto const term = binomial_coefficient * std::pow(insertion_misses, num_insertions);
    result += (j % 2 == 0) ? term : -term;
  }

  return std::clamp(result, 0.0L, 1.0L);
}

std::size_t compute_num_blocks_from_rates(std::size_t dataset_rows,
                                          float filtering_rate,
                                          float target_false_positive_rate)
{
  RAFT_EXPECTS(dataset_rows > 0,
               "dataset_rows must be greater than zero when deriving bloom size.");
  RAFT_EXPECTS(filtering_rate > 0.0f && filtering_rate <= 1.0f,
               "filtering_rate must be in (0, 1].");
  RAFT_EXPECTS(target_false_positive_rate > 0.0f && target_false_positive_rate < 1.0f,
               "target_false_positive_rate must be in (0, 1).");

  auto expected_insertions = std::max<std::size_t>(
    1, static_cast<std::size_t>(std::ceil(static_cast<double>(dataset_rows) * filtering_rate)));
  auto const target = static_cast<long double>(target_false_positive_rate);

  std::size_t upper = 1;
  while (expected_false_positive_rate(expected_insertions, upper) > target) {
    if (upper > default_filter_policy::max_filter_blocks / 2) {
      upper = default_filter_policy::max_filter_blocks;
      RAFT_EXPECTS(expected_false_positive_rate(expected_insertions, upper) <= target,
                   "Requested Bloom filter false-positive rate requires too many blocks.");
      break;
    }
    upper *= 2;
  }

  std::size_t lower = 1;
  while (lower < upper) {
    auto const midpoint = lower + (upper - lower) / 2;
    if (expected_false_positive_rate(expected_insertions, midpoint) <= target) {
      upper = midpoint;
    } else {
      lower = midpoint + 1;
    }
  }
  return lower;
}

}  // namespace

struct bloom_filter::impl {
  using key_type              = bloom_filter::key_type;
  using cuco_filter_type      = cuco::bloom_filter<key_type>;
  using sample_filter_payload = cuvs::neighbors::detail::bloom_filter_data_t<key_type>;

  cuco_filter_type filter;
  std::size_t dataset_rows;
  float estimated_filtering_rate;

  impl(raft::resources const& res,
       std::size_t num_blocks,
       std::size_t dataset_rows_,
       float filtering_rate_)
    : filter(num_blocks, {}, {}, {}, raft::resource::get_cuda_stream(res)),
      dataset_rows(dataset_rows_),
      estimated_filtering_rate(0.0f)
  {
    auto expected_insertions = std::max<std::size_t>(
      1, static_cast<std::size_t>(std::ceil(static_cast<double>(dataset_rows) * filtering_rate_)));
    auto expected_fpr = expected_false_positive_rate(expected_insertions, num_blocks);
    auto rejected_fraction =
      (1.0L - static_cast<long double>(filtering_rate_)) * (1.0L - expected_fpr);
    estimated_filtering_rate = static_cast<float>(std::clamp(rejected_fraction, 0.0L, 0.999L));
  }

  void validate_keys(raft::device_vector_view<const key_type, int64_t> keys) const
  {
    if (keys.extent(0) == 0) { return; }
    auto num_insertions = static_cast<std::size_t>(keys.extent(0));
    RAFT_EXPECTS(num_insertions <= dataset_rows,
                 "Number of keys to add must not exceed dataset_rows.");
  }
};

bloom_filter::bloom_filter(raft::resources const& res,
                           std::size_t dataset_rows,
                           float filtering_rate,
                           float target_false_positive_rate)
  : impl_(std::make_unique<impl>(
      res,
      compute_num_blocks_from_rates(dataset_rows, filtering_rate, target_false_positive_rate),
      dataset_rows,
      filtering_rate))
{
}

bloom_filter::~bloom_filter()                                  = default;
bloom_filter::bloom_filter(bloom_filter&&) noexcept            = default;
bloom_filter& bloom_filter::operator=(bloom_filter&&) noexcept = default;

void bloom_filter::clear(raft::resources const& res)
{
  impl_->filter.clear(raft::resource::get_cuda_stream(res));
}

void bloom_filter::clear_async(raft::resources const& res)
{
  impl_->filter.clear_async(raft::resource::get_cuda_stream(res));
}

void bloom_filter::add(raft::resources const& res,
                       raft::device_vector_view<const key_type, int64_t> keys)
{
  auto stream = raft::resource::get_cuda_stream(res);
  impl_->validate_keys(keys);
  impl_->filter.add(keys.data_handle(), keys.data_handle() + keys.extent(0), stream);
}

void bloom_filter::add_async(raft::resources const& res,
                             raft::device_vector_view<const key_type, int64_t> keys)
{
  auto stream = raft::resource::get_cuda_stream(res);
  impl_->validate_keys(keys);
  impl_->filter.add_async(keys.data_handle(), keys.data_handle() + keys.extent(0), stream);
}

void bloom_filter::contains(raft::resources const& res,
                            raft::device_vector_view<const key_type, int64_t> keys,
                            raft::device_vector_view<std::uint8_t, int64_t> output) const
{
  RAFT_EXPECTS(output.extent(0) >= keys.extent(0),
               "Bloom filter contains output size must be at least keys.size().");
  impl_->filter.contains(keys.data_handle(),
                         keys.data_handle() + keys.extent(0),
                         output.data_handle(),
                         raft::resource::get_cuda_stream(res));
}

void bloom_filter::contains_async(raft::resources const& res,
                                  raft::device_vector_view<const key_type, int64_t> keys,
                                  raft::device_vector_view<std::uint8_t, int64_t> output) const
{
  RAFT_EXPECTS(output.extent(0) >= keys.extent(0),
               "Bloom filter contains output size must be at least keys.size().");
  impl_->filter.contains_async(keys.data_handle(),
                               keys.data_handle() + keys.extent(0),
                               output.data_handle(),
                               raft::resource::get_cuda_stream(res));
}

std::size_t bloom_filter::num_blocks() const noexcept { return impl_->filter.block_extent(); }

float bloom_filter::estimate_filtering_rate() const noexcept
{
  return impl_->estimated_filtering_rate;
}

auto get_bloom_filter_impl(bloom_filter const& filter) noexcept -> bloom_filter::impl const&
{
  return *filter.impl_;
}

}  // namespace cuvs::core

namespace cuvs::neighbors::detail {

bloom_filter_data_t<std::uint32_t> bloom_filter_factory::make(
  cuvs::core::bloom_filter const& filter)
{
  return bloom_filter_data_t<std::uint32_t>{get_bloom_filter_impl(filter).filter.ref()};
}

void* bloom_filter_factory::get_cagra_device_payload(cuvs::core::bloom_filter const& filter,
                                                     cudaStream_t stream)
{
  return cuvs::neighbors::cagra::detail::get_cagra_device_payload(make(filter), stream);
}

std::uint64_t bloom_filter_factory::get_cagra_payload_hash(cuvs::core::bloom_filter const& filter)
{
  return cuvs::neighbors::cagra::detail::cagra_payload_hash(make(filter));
}

}  // namespace cuvs::neighbors::detail

// ---------------------------------------------------------------------------
// 3. Roaring allowlist (real cuco::experimental::roaring_bitmap)
// ---------------------------------------------------------------------------

namespace cuvs::core {
namespace {

using ref_type              = cuco::experimental::roaring_bitmap_ref<std::uint32_t>;
using cuco_bitmap_allocator = rmm::mr::polymorphic_allocator<cuda::std::byte>;
using cuco_bitmap_type = cuco::experimental::roaring_bitmap<std::uint32_t, cuco_bitmap_allocator>;

void validate_dataset_rows(std::size_t dataset_rows)
{
  constexpr std::uint64_t kKeyDomain = std::uint64_t{1} << 32;
  RAFT_EXPECTS(dataset_rows > 0, "dataset_rows must be greater than zero.");
  RAFT_EXPECTS(static_cast<std::uint64_t>(dataset_rows) <= kKeyDomain,
               "dataset_rows exceeds the uint32_t Roaring key domain.");
}

struct device_build_result {
  std::unique_ptr<cuco_bitmap_type> owner;
  std::size_t cardinality{};
};

device_build_result build_from_device_ids(
  raft::resources const& res,
  raft::device_vector_view<const std::uint32_t, std::int64_t> ids,
  bool pre_sorted)
{
  common::nvtx::range<common::nvtx::domain::cuvs> build_scope("roaring_allowlist::build_from_ids");
  auto const stream = raft::resource::get_cuda_stream(res);
  auto const size   = static_cast<std::size_t>(ids.extent(0));
  if (size == 0) { return {}; }

  cuco_bitmap_allocator allocator{};
  auto bitmap            = pre_sorted ? cuco_bitmap_type::from_sorted_unique_indices(
                               ids.data_handle(), ids.data_handle() + size, allocator, stream)
                                      : cuco_bitmap_type::from_indices(
                               ids.data_handle(), ids.data_handle() + size, allocator, stream);
  auto owner             = std::make_unique<cuco_bitmap_type>(std::move(bitmap));
  auto const cardinality = static_cast<std::size_t>(owner->size());
  return {std::move(owner), cardinality};
}

}  // namespace

struct roaring_allowlist::impl {
  std::unique_ptr<cuco_bitmap_type> owner;
  std::optional<ref_type> host_reference;
  rmm::device_uvector<ref_type> device_reference;
  std::size_t cardinality_{};
  std::size_t dataset_rows_{};

  impl(raft::resources const& res, std::size_t dataset_rows, device_build_result&& built)
    : owner(std::move(built.owner)),
      host_reference(owner ? std::make_optional(owner->ref()) : std::nullopt),
      device_reference(owner ? 1 : 0, raft::resource::get_cuda_stream(res)),
      cardinality_(built.cardinality),
      dataset_rows_(dataset_rows)
  {
    static_assert(std::is_trivially_copyable_v<ref_type>);
    if (host_reference) {
      raft::copy(
        device_reference.data(), &host_reference.value(), 1, raft::resource::get_cuda_stream(res));
    }
  }

  [[nodiscard]] ref_type const* reference() const noexcept
  {
    return device_reference.size() == 0 ? nullptr : device_reference.data();
  }
};

roaring_allowlist::roaring_allowlist(std::unique_ptr<impl> impl) noexcept : impl_(std::move(impl))
{
}

roaring_allowlist roaring_allowlist::from_ids(
  raft::resources const& res,
  std::size_t dataset_rows,
  raft::host_vector_view<const key_type, std::int64_t> ids,
  bool pre_sorted)
{
  validate_dataset_rows(dataset_rows);
  auto const size   = static_cast<std::size_t>(ids.extent(0));
  auto const stream = raft::resource::get_cuda_stream(res);
  rmm::device_uvector<key_type> device_ids(size, stream);
  if (size != 0) { raft::copy(device_ids.data(), ids.data_handle(), size, stream); }
  auto device_ids_view = raft::make_device_vector_view<const key_type, std::int64_t>(
    device_ids.data(), static_cast<std::int64_t>(size));
  auto built = build_from_device_ids(res, device_ids_view, pre_sorted);
  return roaring_allowlist{std::make_unique<impl>(res, dataset_rows, std::move(built))};
}

roaring_allowlist roaring_allowlist::from_ids(
  raft::resources const& res,
  std::size_t dataset_rows,
  raft::device_vector_view<const key_type, std::int64_t> ids,
  bool pre_sorted)
{
  validate_dataset_rows(dataset_rows);
  auto built = build_from_device_ids(res, ids, pre_sorted);
  return roaring_allowlist{std::make_unique<impl>(res, dataset_rows, std::move(built))};
}

roaring_allowlist::~roaring_allowlist()                                       = default;
roaring_allowlist::roaring_allowlist(roaring_allowlist&&) noexcept            = default;
roaring_allowlist& roaring_allowlist::operator=(roaring_allowlist&&) noexcept = default;

std::size_t roaring_allowlist::dataset_rows() const noexcept { return impl_->dataset_rows_; }

std::size_t roaring_allowlist::cardinality() const noexcept { return impl_->cardinality_; }

bool roaring_allowlist::empty() const noexcept { return cardinality() == 0; }

std::size_t roaring_allowlist::size_bytes() const noexcept
{
  auto bytes = impl_->device_reference.size() * sizeof(ref_type);
  if (impl_->owner) { bytes += static_cast<std::size_t>(impl_->owner->size_bytes()); }
  return bytes;
}

roaring_allowlist_view roaring_allowlist::view() const noexcept
{
  return roaring_allowlist_view{impl_->reference(), dataset_rows(), cardinality()};
}

}  // namespace cuvs::core
