/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "common.cuh"
#include "level_file.cuh"
#include "row_file.hpp"
#include "row_order.cuh"

#include <cuvs/neighbors/ivf_rabitq_bitplane.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/util/cuda_rt_essentials.hpp>
#include <raft/util/integer_utils.hpp>

#include <raft/core/memory_type.hpp>

#include <rmm/mr/pinned_host_memory_resource.hpp>

#include <exception>
#include <type_traits>
#include <utility>
#include <vector>

namespace cuvs::neighbors::ivf_rabitq {

namespace {
/** The code dimensionality of `dim` (checked, see checked_padded_dim). */
auto padded(uint32_t dim) -> uint32_t { return detail::bitplane::checked_padded_dim(dim); }

/**
 * The number of rows (checked: at most kMaxIndexRows, the limit of the build and the loader, so
 * that every dataset index fits the id map; checked_n_rows checks the size arithmetic first).
 */
auto checked_rows(int64_t n_rows) -> int64_t
{
  const int64_t n = detail::bitplane::checked_n_rows(n_rows);
  RAFT_EXPECTS(n <= detail::bitplane::kMaxIndexRows,
               "ivf_rabitq bit-plane index: at most 2^31 - 1 rows are supported");
  return n;
}

}  // namespace

namespace {
/** Bytes between rows of level `k` (level 0's code rows, or a later level's records). */
auto level_stride(uint32_t padded_dim,
                  const std::vector<uint32_t>& level_bits,
                  record_layout layout,
                  uint32_t k) -> uint32_t
{
  return k == 0 ? padded_dim * level_bits[0] / 8
                : detail::bitplane::record_bytes(
                    padded_dim, level_bits[k], detail::bitplane::record_alignment(layout));
}

/**
 * Bytes of the array of level `k` (no overflow: the constructor checks the rows and the dimension
 * first, so every level is below 2^63 bytes).
 */
auto level_array_bytes(int64_t n_rows,
                       uint32_t padded_dim,
                       const std::vector<uint32_t>& level_bits,
                       record_layout layout,
                       uint32_t k) -> int64_t
{
  return k == 0 ? n_rows * padded_dim * level_bits[0] / 8
                : detail::bitplane::record_level_bytes(
                    n_rows, level_stride(padded_dim, level_bits, layout, k));
}

/** Bytes of the arrays of levels [first, last). */
auto levels_bytes(int64_t n_rows,
                  uint32_t padded_dim,
                  const std::vector<uint32_t>& level_bits,
                  record_layout layout,
                  uint32_t first,
                  uint32_t last) -> int64_t
{
  int64_t total = 0;
  for (uint32_t k = first; k < last; k++) {
    total += level_array_bytes(n_rows, padded_dim, level_bits, layout, k);
  }
  return total;
}

auto resolve_device_levels(uint32_t device_levels, size_t n_levels) -> uint32_t
{
  return device_levels == 0 ? static_cast<uint32_t>(n_levels) : device_levels;
}

/** The device pointer of pinned host memory (checked). */
template <typename V>
auto device_pointer(V* p) -> V*
{
  if (p == nullptr) { return nullptr; }
  const auto info = raft::get_pointer_memory_info(p);
  RAFT_EXPECTS(info.type != raft::memory_type::host && info.device_pointer != nullptr,
               "ivf_rabitq bit-plane index: the pinned memory resource returned memory the "
               "device cannot access");
  return static_cast<V*>(info.device_pointer);
}
}  // namespace

// the kernels' id map type is the index's (every dataset index fits it: see kMaxIndexRows)
static_assert(
  std::is_same_v<bitplane_index<float, int64_t>::id_map_type, detail::bitplane::id_map_t>);
static_assert(
  std::is_same_v<bitplane_index<half, int64_t>::id_map_type, detail::bitplane::id_map_t>);

/**
 * The pinned host arrays of an index (the levels kept in host memory, their factors, a host id
 * map) and the pinned memory resource they come from, owned together. They do not come from the
 * resources the index is built or loaded with, so the index does not depend on their lifetime (a
 * pinned vector of those resources frees itself through their pinned memory resource).
 */
template <typename T, typename IdxT>
struct bitplane_index<T, IdxT>::pinned_arrays {
  pinned_arrays()                                        = default;
  pinned_arrays(const pinned_arrays&)                    = delete;
  auto operator=(const pinned_arrays&) -> pinned_arrays& = delete;
  ~pinned_arrays()
  {
    for (const auto& [p, bytes] : blocks_) {
      mr_.deallocate_sync(p, bytes);
    }
  }

  /** `n` elements of pinned host memory (none for 0), with a clear message on failure. */
  template <typename V>
  auto allocate(int64_t n, const char* what) -> V*
  {
    if (n == 0) { return nullptr; }
    const auto bytes = static_cast<size_t>(n) * sizeof(V);
    void* p          = nullptr;
    try {
      p = mr_.allocate_sync(bytes);  // aligned to 256 bytes
    } catch (const std::exception& e) {
      RAFT_FAIL(
        "ivf_rabitq bit-plane index: cannot allocate %zu bytes of pinned host memory for %s: %s. "
        "Keep more in device memory (device_levels, id_map).",
        bytes,
        what,
        e.what());
    }
    blocks_.emplace_back(p, bytes);
    return static_cast<V*>(p);
  }
  /**
   * `n` bytes of pinned host memory from a 4 KiB boundary (for `O_DIRECT` reads into it), none for
   * 0; 4 KiB more is allocated (and counted by `bytes()`) for the alignment.
   */
  auto allocate_page_aligned(int64_t n, const char* what) -> uint8_t*
  {
    if (n == 0) { return nullptr; }
    constexpr uintptr_t A = cuvs::util::file_record_reader::kAlignment;
    auto* raw             = this->template allocate<uint8_t>(n + static_cast<int64_t>(A), what);
    auto* p               = reinterpret_cast<uint8_t*>(
      raft::round_up_safe<uintptr_t>(reinterpret_cast<uintptr_t>(raw), A));
    aligned_.emplace_back(p, raw);
    return p;
  }
  /** Free an allocation of `allocate` or `allocate_page_aligned` (nullptr: nothing). */
  void free(void* p)
  {
    for (auto it = aligned_.begin(); it != aligned_.end(); ++it) {
      if (it->first == p) {
        p = it->second;
        aligned_.erase(it);
        break;
      }
    }
    for (auto it = blocks_.begin(); it != blocks_.end(); ++it) {
      if (it->first == p) {
        mr_.deallocate_sync(it->first, it->second);
        blocks_.erase(it);
        return;
      }
    }
  }
  /** Bytes of pinned host memory held. */
  [[nodiscard]] auto bytes() const noexcept -> uint64_t
  {
    uint64_t total = 0;
    for (const auto& b : blocks_) {
      total += b.second;
    }
    return total;
  }

  uint8_t* codes   = nullptr;  ///< the records of the host levels (from a 4 KiB boundary)
  id_map_type* ids = nullptr;  ///< the id map, when it is in host memory

 private:
  rmm::mr::pinned_host_memory_resource mr_;
  std::vector<std::pair<void*, size_t>> blocks_;
  std::vector<std::pair<void*, void*>> aligned_;  ///< allocate_page_aligned: {aligned, raw}
};

template <typename T, typename IdxT>
bitplane_index<T, IdxT>::bitplane_index(raft::resources const& res)
  : centers_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    center_norms_(raft::make_device_vector<float, int64_t>(res, 0)),
    rotated_centers_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    list_offsets_(raft::make_device_vector<int64_t, int64_t>(res, 0)),
    list_sizes_(raft::make_device_vector<uint32_t, int64_t>(res, 0)),
    max_residual_norms_(raft::make_device_vector<float, int64_t>(res, 0)),
    indices_(raft::make_device_vector<id_map_type, int64_t>(res, 0)),
    codes_(raft::make_device_vector<uint8_t, int64_t>(res, 0)),
    factors_(raft::make_device_vector<float, int64_t>(res, 0)),
    factors0_half_(raft::make_device_matrix<half, int64_t>(res, 0, 4)),
    factor0_scales_(raft::make_device_matrix<float, int64_t>(res, 0, 4)),
    rotation_matrix_(raft::make_device_matrix<float, int64_t>(res, 0, 0)),
    fht_rotator_(res)
{
}

template <typename T, typename IdxT>
bitplane_index<T, IdxT>::bitplane_index(raft::resources const& res,
                                        cuvs::distance::DistanceType metric,
                                        int64_t n_rows,
                                        uint32_t dim,
                                        uint32_t n_lists,
                                        const std::vector<uint32_t>& level_bits,
                                        rotation_kind rotation,
                                        factor_dtype level0_factors,
                                        uint32_t device_levels,
                                        memory_placement id_map,
                                        record_layout refine_records,
                                        bool allocate_host_levels)
  : metric_(metric),
    n_rows_(checked_rows(n_rows)),
    dim_(dim),
    padded_dim_(padded(dim)),
    n_lists_(n_lists),
    level_bits_(level_bits),
    rotation_(rotation),
    f0_dtype_(level0_factors),
    device_levels_(resolve_device_levels(device_levels, level_bits.size())),
    id_map_(id_map),
    refine_records_(refine_records),
    centers_(raft::make_device_matrix<float, int64_t>(res, n_lists, dim)),
    center_norms_(raft::make_device_vector<float, int64_t>(res, n_lists)),
    rotated_centers_(raft::make_device_matrix<float, int64_t>(res, n_lists, padded(dim))),
    list_offsets_(raft::make_device_vector<int64_t, int64_t>(res, int64_t{n_lists} + 1)),
    list_sizes_(raft::make_device_vector<uint32_t, int64_t>(res, n_lists)),
    max_residual_norms_(raft::make_device_vector<float, int64_t>(res, n_lists)),
    indices_(raft::make_device_vector<id_map_type, int64_t>(
      res, id_map == memory_placement::device ? n_rows : 0)),
    codes_(raft::make_device_vector<uint8_t, int64_t>(res, 0)),
    factors_(raft::make_device_vector<float, int64_t>(res, 0)),
    factors0_half_(raft::make_device_matrix<half, int64_t>(
      res, level0_factors == factor_dtype::float16 ? n_rows : 0, 4)),
    factor0_scales_(raft::make_device_matrix<float, int64_t>(
      res, level0_factors == factor_dtype::float16 ? n_lists : 0, 4)),
    rotation_matrix_(
      raft::make_device_matrix<float, int64_t>(res,
                                               rotation == rotation_kind::haar ? padded(dim) : 0,
                                               rotation == rotation_kind::haar ? padded(dim) : 0)),
    fht_rotator_(res)
{
  detail::bitplane::check_metric(metric);
  const auto layout = detail::bitplane::make_level_layout(level_bits);
  bits_per_dim_     = layout.total_bits;
  RAFT_EXPECTS(level_bits[0] == 1 || level_bits[0] == 2 || level_bits[0] == 4,
               "ivf_rabitq bit-plane index: level 0 must have 1, 2 or 4 bits");
  RAFT_EXPECTS(device_levels_ >= 1 && device_levels_ <= n_levels(),
               "ivf_rabitq bit-plane index: device_levels must be in [1, number of levels] (or 0)");
  RAFT_EXPECTS(id_map == memory_placement::device || id_map == memory_placement::host,
               "ivf_rabitq bit-plane index: invalid id map placement");
  RAFT_EXPECTS(refine_records == record_layout::aligned || refine_records == record_layout::packed,
               "ivf_rabitq bit-plane index: invalid record layout");
  const uint32_t nl = n_levels();
  codes_            = raft::make_device_vector<uint8_t, int64_t>(
    res, levels_bytes(n_rows, padded_dim_, level_bits, refine_records_, 0, device_levels_));
  factors_ = raft::make_device_vector<float, int64_t>(
    res, f0_dtype_ == factor_dtype::float32 ? n_rows * 4 : 0);
  if ((device_levels_ < nl && allocate_host_levels) || id_map == memory_placement::host) {
    pinned_ = std::make_shared<pinned_arrays>();
    if (device_levels_ < nl && allocate_host_levels) {
      pinned_->codes = pinned_->allocate_page_aligned(
        levels_bytes(n_rows, padded_dim_, level_bits, refine_records_, device_levels_, nl),
        "the host code levels");
      host_levels_ = nl - device_levels_;
    }
    if (id_map == memory_placement::host) {
      pinned_->ids = pinned_->template allocate<id_map_type>(n_rows, "the id map");
    }
  }
  set_pointers();
}

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::set_pointers()
{
  const uint32_t nl = n_levels();
  level_ptr_.assign(nl, nullptr);
  uint8_t* hc = device_pointer(pinned_ ? pinned_->codes : nullptr);
  // device: the records of levels 1 .. device_levels - 1 (whole 4 KiB blocks each), then level 0;
  // host: the records of the next host_levels levels; the levels after them (on a level file, or
  // not attached) have no array
  const uint32_t host_end = device_levels_ + host_levels_;
  int64_t off             = 0;
  for (uint32_t k = 1; k < nl; k++) {
    if (k == device_levels_) { off = 0; }
    level_ptr_[k] = k < device_levels_ ? codes_.data_handle() + off
                    : k < host_end     ? (hc ? hc + off : nullptr)
                                       : nullptr;
    off += level_array_bytes(n_rows_, padded_dim_, level_bits_, refine_records_, k);
  }
  level_ptr_[0] =
    codes_.data_handle() +
    levels_bytes(n_rows_, padded_dim_, level_bits_, refine_records_, 1, device_levels_);
  ids_ptr_ = id_map_ == memory_placement::device ? indices_.data_handle()
                                                 : device_pointer(pinned_ ? pinned_->ids : nullptr);
}

template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::level_record_bytes(uint32_t k) const noexcept -> uint32_t
{
  return level_stride(padded_dim_, level_bits_, refine_records_, k);
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::level_row_offset(uint32_t k, int64_t pos) const noexcept -> int64_t
{
  // in 64 bits for every position (the kernels' row_offset takes positions below 2^31)
  const int64_t stride    = level_stride(padded_dim_, level_bits_, refine_records_, k);
  const int64_t per_block = k == 0 ? 0 : detail::bitplane::records_per_block(stride);
  if (per_block == 0) { return pos * stride; }
  return pos / per_block * detail::bitplane::kRecordBlockBytes + pos % per_block * stride;
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::level_bytes(uint32_t k) const noexcept -> int64_t
{
  return level_array_bytes(n_rows_, padded_dim_, level_bits_, refine_records_, k);
}

template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::centers() noexcept
  -> raft::device_matrix_view<float, int64_t, raft::row_major>
{
  return centers_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::centers() const noexcept
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  return raft::make_const_mdspan(centers_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::center_norms() noexcept -> raft::device_vector_view<float, int64_t>
{
  return center_norms_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::center_norms() const noexcept
  -> raft::device_vector_view<const float, int64_t>
{
  return raft::make_const_mdspan(center_norms_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotated_centers() noexcept
  -> raft::device_matrix_view<float, int64_t, raft::row_major>
{
  return rotated_centers_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotated_centers() const noexcept
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  return raft::make_const_mdspan(rotated_centers_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_offsets() noexcept -> raft::device_vector_view<int64_t, int64_t>
{
  return list_offsets_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_offsets() const noexcept
  -> raft::device_vector_view<const int64_t, int64_t>
{
  return raft::make_const_mdspan(list_offsets_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_sizes() noexcept -> raft::device_vector_view<uint32_t, int64_t>
{
  return list_sizes_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::list_sizes() const noexcept
  -> raft::device_vector_view<const uint32_t, int64_t>
{
  return raft::make_const_mdspan(list_sizes_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::max_residual_norms() noexcept
  -> raft::device_vector_view<float, int64_t>
{
  return max_residual_norms_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::max_residual_norms() const noexcept
  -> raft::device_vector_view<const float, int64_t>
{
  return raft::make_const_mdspan(max_residual_norms_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::indices() noexcept -> raft::device_vector_view<id_map_type, int64_t>
{
  return raft::make_device_vector_view<id_map_type, int64_t>(ids_ptr_, n_rows_);
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::indices() const noexcept
  -> raft::device_vector_view<const id_map_type, int64_t>
{
  return raft::make_device_vector_view<const id_map_type, int64_t>(ids_ptr_, n_rows_);
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotation_matrix() noexcept
  -> raft::device_matrix_view<float, int64_t, raft::row_major>
{
  return rotation_matrix_.view();
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::rotation_matrix() const noexcept
  -> raft::device_matrix_view<const float, int64_t, raft::row_major>
{
  return raft::make_const_mdspan(rotation_matrix_.view());
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::fht_rotator() const noexcept
  -> const cuvs::preprocessing::quantize::rabitq::rotator<float>&
{
  return fht_rotator_;
}
template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::fht_rotator() noexcept
  -> cuvs::preprocessing::quantize::rabitq::rotator<float>&
{
  return fht_rotator_;
}

namespace {
void check_row_order(row_order order)
{
  RAFT_EXPECTS(order == row_order::dataset || order == row_order::index,
               "ivf_rabitq bit-plane index: invalid row_order");
}
}  // namespace

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::update_rows(
  raft::resources const& res,
  raft::device_matrix_view<const T, int64_t, raft::row_major> rows,
  row_order order)
{
  RAFT_EXPECTS(rows.extent(0) == n_rows_ && rows.extent(1) == dim_,
               "ivf_rabitq bit-plane index: the rows must be [size(), dim()]");
  check_row_order(order);
  detail::bitplane::check_row_samples(res,
                                      row_fingerprint_,
                                      order,
                                      uint64_t{dim_} * sizeof(T),
                                      reinterpret_cast<const uint8_t*>(rows.data_handle()),
                                      "the device rows",
                                      "ivf_rabitq bit-plane index");
  rows_ = rows;
  row_file_.reset();
  pinned_rows_.reset();
  rows_order_ = order;
}

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::update_rows(
  raft::resources const& res,
  raft::host_matrix_view<const T, int64_t, raft::row_major> rows,
  row_order order)
{
  RAFT_EXPECTS(rows.extent(0) == n_rows_ && rows.extent(1) == dim_,
               "ivf_rabitq bit-plane index: the rows must be [size(), dim()]");
  check_row_order(order);
  const auto info = raft::get_pointer_memory_info(rows.data_handle());
  RAFT_EXPECTS(info.type != raft::memory_type::host && info.device_pointer != nullptr,
               "ivf_rabitq bit-plane index: host rows must be accessible from the device (pinned, "
               "registered or managed memory)");
  detail::bitplane::check_row_samples(res,
                                      row_fingerprint_,
                                      order,
                                      uint64_t{dim_} * sizeof(T),
                                      reinterpret_cast<const uint8_t*>(info.device_pointer),
                                      "the host rows",
                                      "ivf_rabitq bit-plane index");
  rows_ = raft::make_device_matrix_view<const T, int64_t>(info.device_pointer, n_rows_, dim_);
  row_file_.reset();
  pinned_rows_.reset();
  rows_order_ = order;
}

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::update_rows(raft::resources const&, const row_file& file)
{
  RAFT_EXPECTS(file.offset % sizeof(T) == 0,
               "ivf_rabitq bit-plane index: the row file offset must be a multiple of the element "
               "size");
  RAFT_EXPECTS(file.io_mode == io_mode::pinned || file.io_mode == io_mode::buffered ||
                 file.io_mode == io_mode::direct,
               "ivf_rabitq bit-plane index: invalid row file io_mode");
  check_row_order(file.order);
  const uint64_t row_bytes = uint64_t{dim_} * sizeof(T);
  const auto n             = static_cast<uint64_t>(n_rows_);
  std::shared_ptr<detail::bitplane::row_file_source> source;
  std::shared_ptr<pinned_arrays> pinned;
  const uint8_t* pinned_rows = nullptr;  // the first row, in `pinned`
  if (file.io_mode == io_mode::pinned) {
    // the whole range [offset, offset + n * row_bytes) in one aligned extent, read with O_DIRECT
    // where the file system supports it (the reader opens the file and checks its size)
    using reader_t       = cuvs::util::file_record_reader;
    constexpr uint64_t A = reader_t::kAlignment;
    reader_t reader(file.path, file.offset, row_bytes, n, true, file.io_threads);
    const uint64_t lo = file.offset / A * A;
    const uint64_t hi = raft::round_up_safe<uint64_t>(file.offset + n * row_bytes, A);
    pinned            = std::make_shared<pinned_arrays>();
    auto* raw         = pinned->template allocate<uint8_t>(static_cast<int64_t>(hi - lo + A),
                                                   "the rows of a row file (io_mode::pinned)");
    auto* base        = reinterpret_cast<uint8_t*>(
      raft::round_up_safe<uintptr_t>(reinterpret_cast<uintptr_t>(raw), uintptr_t{A}));
    reader_t::plan p;
    p.extents.push_back(reader_t::extent{lo, hi - lo, 0});
    p.staging_bytes = hi - lo;
    reader.read(p, base);
    pinned_rows = base + (file.offset - lo);
  } else {
    // opens the file and checks its size: at least offset + n_rows * dim * sizeof(T)
    source = std::make_shared<detail::bitplane::row_file_source>(
      file.path, file.offset, row_bytes, n, file.io_mode == io_mode::direct, file.io_threads);
  }
  detail::bitplane::check_row_samples(row_fingerprint_,
                                      file.order,
                                      row_bytes,
                                      source ? &source->reader : nullptr,
                                      pinned_rows,
                                      file.path,
                                      "ivf_rabitq bit-plane index");
  if (pinned) {
    rows_ = raft::make_device_matrix_view<const T, int64_t>(
      device_pointer(reinterpret_cast<const T*>(pinned_rows)), n_rows_, dim_);
    row_file_.reset();
    pinned_rows_ = std::move(pinned);
  } else {
    rows_.reset();
    row_file_ = std::move(source);
    pinned_rows_.reset();
  }
  rows_order_ = file.order;
}

template <typename T, typename IdxT>
void bitplane_index<T, IdxT>::update_levels(raft::resources const& res, const level_file& file)
{
  namespace bp = detail::bitplane;
  RAFT_EXPECTS(file.io_mode == io_mode::buffered || file.io_mode == io_mode::direct,
               "ivf_rabitq bit-plane index: a level file is read with io_mode::buffered or "
               "io_mode::direct (host_levels keeps refine levels in pinned host memory)");
  const uint32_t nl = n_levels();
  RAFT_EXPECTS(device_levels_ < nl,
               "ivf_rabitq bit-plane index: every level of this index is in device memory");
  RAFT_EXPECTS(file.host_levels <= nl - device_levels_,
               "ivf_rabitq bit-plane index: host_levels (%u) is more than the %u refine levels "
               "after device_levels",
               file.host_levels,
               nl - device_levels_);
  const auto h = bp::read_level_file_header(file.path);
  bp::check_level_file_header(res, *this, h, file.path);
  const uint64_t end      = h.level_offset[nl - 1] + h.level_bytes[nl - 1];
  const uint64_t n_blocks = end / bp::kRecordBlockBytes;
  const uint32_t first    = device_levels_ + file.host_levels;  // the first level on the file
  std::vector<uint32_t> strides(nl, 0);
  for (uint32_t k = 1; k < nl; k++) {
    strides[k] = level_record_bytes(k);
  }
  // Before the index changes: the sampled records of every level past device_levels (those to be
  // pinned too), through a reader with O_DIRECT where the file system supports it, which also
  // reads the host levels (so they do not fill the page cache); and the source of the levels that
  // stay on the file, by io_mode (opens the file and checks its size).
  bp::level_file_source attach(file.path, n_blocks, true, file.io_threads, h, device_levels_);
  bp::check_level_file_records(attach, strides, file.path, device_levels_);
  // the host levels: contiguous in the file and in the index's host array, both from a 4 KiB
  // boundary, in whole 4 KiB blocks: one extent of the file, of exactly their arrays' size
  const int64_t bytes =
    levels_bytes(n_rows_, padded_dim_, level_bits_, refine_records_, device_levels_, first);
  const uint64_t from = h.level_offset[device_levels_];
  const uint64_t to   = first < nl ? h.level_offset[first] : end;
  RAFT_EXPECTS(static_cast<uint64_t>(bytes) == to - from,
               "ivf_rabitq bit-plane index: %s does not lay out the levels of this index",
               file.path.c_str());
  std::shared_ptr<bp::level_file_source> source;
  if (first < nl) {
    source = std::make_shared<bp::level_file_source>(
      file.path, n_blocks, file.io_mode == io_mode::direct, file.io_threads, h, first);
  }
  // Drop the levels held past device_levels (an attached source and the pinned levels) before
  // anything is allocated or read, so that a failed allocation or read leaves neither a stale
  // source nor a partial array; the pinned peak is the larger of the old and the new levels.
  level_file_.reset();
  if (pinned_ && pinned_->codes != nullptr) {
    pinned_->free(pinned_->codes);
    pinned_->codes = nullptr;
  }
  host_levels_ = 0;
  set_pointers();
  if (file.host_levels > 0) {
    // the host levels' extent, which the reader splits across its team, into an array of exactly
    // their size (a failed allocation leaves the levels dropped, as a failed read does)
    if (!pinned_) { pinned_ = std::make_shared<pinned_arrays>(); }
    uint8_t* codes = pinned_->allocate_page_aligned(bytes, "the host code levels");
    cuvs::util::file_record_reader::plan p;
    p.extents.push_back(
      cuvs::util::file_record_reader::extent{from, static_cast<uint64_t>(bytes), 0});
    p.staging_bytes = static_cast<uint64_t>(bytes);
    try {
      if (bp::level_read_test_failures().load() > 0) {
        bp::level_read_test_failures()--;
        p.extents[0].bytes = p.extents[0].bytes / 2 / bp::kRecordBlockBytes * bp::kRecordBlockBytes;
        p.staging_bytes    = p.extents[0].bytes;
        attach.blocks->reader.read(p, codes);
        RAFT_FAIL("ivf_rabitq bit-plane index: injected level file read failure (test hook)");
      }
      attach.blocks->reader.read(p, codes);
    } catch (...) {
      // the levels are partly read: they stay dropped, so that a search fails until a later attach
      pinned_->free(codes);
      throw;
    }
    pinned_->codes = codes;
  }
  level_file_  = std::move(source);
  host_levels_ = file.host_levels;
  set_pointers();
}

namespace detail::bitplane {
auto level_read_test_failures() noexcept -> std::atomic<int>&
{
  static std::atomic<int> failures{0};
  return failures;
}
}  // namespace detail::bitplane

template <typename T, typename IdxT>
auto bitplane_index<T, IdxT>::pinned_bytes() const noexcept -> uint64_t
{
  return (pinned_ ? pinned_->bytes() : 0) + (pinned_rows_ ? pinned_rows_->bytes() : 0);
}

template struct bitplane_index<float, int64_t>;
template struct bitplane_index<half, int64_t>;

}  // namespace cuvs::neighbors::ivf_rabitq
