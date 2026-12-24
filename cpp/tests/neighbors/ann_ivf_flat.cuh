/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "../../src/neighbors/detail/ann_utils.cuh"
#include "../test_utils.cuh"
#include "ann_utils.cuh"
#include "naive_knn.cuh"

#include <cuda/stream>
#include <cuvs/core/bitset.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/ivf_flat.hpp>
#include <raft/linalg/normalize.cuh>

#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/linalg/add.cuh>
#include <raft/linalg/map.cuh>
#include <raft/matrix/gather.cuh>
#include <raft/util/fast_int_div.cuh>
#include <raft/util/pow2_utils.cuh>
#include <rmm/cuda_stream_pool.hpp>

#include <algorithm>
#include <memory>
#include <optional>
#include <vector>

namespace cuvs::neighbors::ivf_flat {

struct test_ivf_sample_filter {
  static constexpr unsigned offset = 300;
};

/**
 * Computes the mean vector of every non-empty inverted list in a single launch, using the same
 * DataT -> float scaling (`mapping<float>`) as `copy_selected<float>`.
 */
template <typename DataT, typename IdxT>
RAFT_KERNEL compute_list_means_kernel(const DataT* database,
                                      const uint32_t* list_sizes,
                                      IdxT* const* list_indices,
                                      uint32_t n_lists,
                                      uint32_t dim,
                                      float* centroids)
{
  const uint32_t l = blockIdx.y;
  const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
  if (l >= n_lists || j >= dim) { return; }
  const uint32_t size = list_sizes[l];
  if (size == 0) { return; }
  const IdxT* inds = list_indices[l];
  double sum       = 0.0;
  for (uint32_t r = 0; r < size; ++r) {
    const auto row = static_cast<size_t>(inds[r]);
    sum += static_cast<double>(
      cuvs::spatial::knn::detail::utils::mapping<float>{}(database[row * dim + j]));
  }
  centroids[static_cast<size_t>(l) * dim + j] = static_cast<float>(sum / static_cast<double>(size));
}

/**
 * Whether the element `i` of the data of an interleaved list of `list_size` rows of `dim`
 * components holds a component of a row, rather than padding.
 */
struct interleaved_list_mask {
  uint32_t dim;
  uint32_t list_size;
  raft::util::FastIntDiv<int32_t> chunk_size;  // veclen

  __device__ auto operator()(uint32_t i) const -> bool
  {
    using interleaved_group   = raft::Pow2<kIndexGroupSize>;
    uint32_t max_group_offset = interleaved_group::roundDown(list_size);
    if (i < max_group_offset * dim) { return true; }
    uint32_t surplus    = (i - max_group_offset * dim);
    uint32_t ingroup_id = interleaved_group::mod(static_cast<int32_t>(surplus) / chunk_size);
    return ingroup_id < (list_size - max_group_offset);
  }
};

template <typename DataT, typename IdxT>
RAFT_KERNEL gather_lists_batch_kernel(const DataT* database,
                                      const uint32_t* list_sizes,
                                      const uint32_t* list_offsets,
                                      IdxT* const* list_indices,
                                      uint32_t batch_begin,
                                      uint32_t n_batch_lists,
                                      uint32_t batch_row_start,
                                      uint32_t dim,
                                      DataT* flat_codes)
{
  for (uint32_t bi = blockIdx.y; bi < n_batch_lists; bi += gridDim.y) {
    const uint32_t label = batch_begin + bi;
    const uint32_t size  = list_sizes[label];
    if (size == 0) { continue; }
    const uint32_t row_base = list_offsets[label] - batch_row_start;
    const IdxT* inds        = list_indices[label];
    for (uint32_t r = 0; r < size; ++r) {
      const size_t src_row = static_cast<size_t>(inds[r]);
      const size_t dst_row = static_cast<size_t>(row_base + r);
      for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < dim;
           j += gridDim.x * blockDim.x) {
        flat_codes[dst_row * dim + j] = database[src_row * dim + j];
      }
    }
  }
}

template <typename DataT>
RAFT_KERNEL check_unpacked_batch_kernel(const DataT* flat_codes,
                                        const DataT* unpacked_codes,
                                        const uint32_t* list_sizes,
                                        const uint32_t* list_offsets,
                                        uint32_t batch_begin,
                                        uint32_t n_batch_lists,
                                        uint32_t batch_row_start,
                                        uint32_t dim,
                                        uint32_t num_counts,
                                        uint32_t unpack_count_col,
                                        uint32_t* counts)
{
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t bi = blockIdx.y; bi < n_batch_lists; bi += gridDim.y) {
    const uint32_t label = batch_begin + bi;
    const uint32_t size  = list_sizes[label];
    if (size == 0) { continue; }
    const size_t base_elem  = static_cast<size_t>(list_offsets[label] - batch_row_start) * dim;
    const uint32_t n_elems  = size * dim;
    const uint32_t n_iters  = raft::ceildiv(n_elems, stride);
    uint32_t local_mismatch = 0;
    for (uint32_t it = 0; it < n_iters; ++it) {
      const uint32_t i = (it * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
      const bool mismatch =
        (i < n_elems) && !(flat_codes[base_elem + i] == unpacked_codes[base_elem + i]);
      local_mismatch += static_cast<uint32_t>(__syncthreads_count(mismatch));
    }
    if (threadIdx.x == 0 && local_mismatch > 0) {
      atomicAdd(counts + static_cast<size_t>(label) * num_counts + unpack_count_col,
                local_mismatch);
    }
  }
}

template <typename DataT>
RAFT_KERNEL check_packed_lists_kernel(DataT* const* idx_data_ptrs,
                                      DataT* const* extend_data_ptrs,
                                      const uint32_t* list_sizes,
                                      uint32_t n_lists,
                                      uint32_t dim,
                                      raft::util::FastIntDiv<int32_t> veclen_div,
                                      uint32_t num_counts,
                                      uint32_t masked_col,
                                      uint32_t pack_mismatch_col,
                                      uint32_t* counts)
{
  using interleaved_group = raft::Pow2<kIndexGroupSize>;
  const uint32_t stride   = gridDim.x * blockDim.x;
  for (uint32_t label = blockIdx.y; label < n_lists; label += gridDim.y) {
    const uint32_t size = list_sizes[label];
    if (size == 0) { continue; }
    const uint32_t padded_size = interleaved_group::roundUp(size);
    const uint32_t n_elems     = padded_size * dim;
    const uint32_t n_iters     = raft::ceildiv(n_elems, stride);
    const DataT* idx_data      = idx_data_ptrs[label];
    const DataT* extend_data   = extend_data_ptrs[label];
    interleaved_list_mask mask{dim, size, veclen_div};
    uint32_t local_masked   = 0;
    uint32_t local_mismatch = 0;
    for (uint32_t it = 0; it < n_iters; ++it) {
      const uint32_t i    = (it * gridDim.x + blockIdx.x) * blockDim.x + threadIdx.x;
      const bool m        = (i < n_elems) && mask(i);
      const bool mismatch = m && !(idx_data[i] == extend_data[i]);
      local_masked += static_cast<uint32_t>(__syncthreads_count(m));
      local_mismatch += static_cast<uint32_t>(__syncthreads_count(mismatch));
    }
    if (threadIdx.x == 0) {
      auto* list_counts = counts + static_cast<size_t>(label) * num_counts;
      if (local_masked > 0) { atomicAdd(list_counts + masked_col, local_masked); }
      if (local_mismatch > 0) { atomicAdd(list_counts + pack_mismatch_col, local_mismatch); }
    }
  }
}

template <typename IdxT>
struct AnnIvfFlatInputs {
  IdxT num_queries;
  IdxT num_db_vecs;
  IdxT dim;
  IdxT k;
  IdxT nprobe;
  IdxT nlist;
  cuvs::distance::DistanceType metric;
  bool adaptive_centers;
  bool host_dataset = false;
  // The kernel_copy_overlapping option is only applicable when host dataset is enabled.
  bool kernel_copy_overlapping = false;
  // By default, testPacker and testFilter reuse the index trained by testIVFFlat. If set, they
  // build their own indexes instead (kmeans_trainset_fraction = 1 and add_data_on_build = true,
  // respectively), and the case does not use the index cache of the fixture.
  bool independent_builds = false;
};

template <typename IdxT>
::std::ostream& operator<<(::std::ostream& os, const AnnIvfFlatInputs<IdxT>& p)
{
  os << "{ " << p.num_queries << ", " << p.num_db_vecs << ", " << p.dim << ", " << p.k << ", "
     << p.nprobe << ", " << p.nlist << ", "
     << cuvs::neighbors::print_metric{static_cast<cuvs::distance::DistanceType>((int)p.metric)}
     << ", " << p.adaptive_centers << "," << p.host_dataset << "," << p.kernel_copy_overlapping
     << "," << p.independent_builds << '}';
  return os;
}

/**
 * Everything that determines the database and the indexes of a case. SetUp() draws the database
 * first from a fixed seed, so it depends only on (num_db_vecs, dim) and DataT; each fixture
 * instantiation has its own cache. The other parameters (num_queries, k, nprobe) only affect the
 * queries and the searches.
 */
template <typename IdxT>
struct ivf_flat_build_key {
  IdxT num_db_vecs;
  IdxT dim;
  IdxT nlist;
  cuvs::distance::DistanceType metric;
  bool adaptive_centers;
  bool host_dataset;
  bool kernel_copy_overlapping;

  bool operator==(const ivf_flat_build_key&) const = default;
};

template <typename IdxT>
auto make_ivf_flat_build_key(const AnnIvfFlatInputs<IdxT>& p) -> ivf_flat_build_key<IdxT>
{
  return ivf_flat_build_key<IdxT>{p.num_db_vecs,
                                  p.dim,
                                  p.nlist,
                                  p.metric,
                                  p.adaptive_centers,
                                  p.host_dataset,
                                  p.kernel_copy_overlapping};
}

/** Everything the brute-force ground-truth reference depends on (per DataT fixture). */
template <typename IdxT>
struct ivf_flat_naive_key {
  IdxT num_queries;
  IdxT num_db_vecs;
  IdxT dim;
  IdxT k;
  cuvs::distance::DistanceType metric;

  bool operator==(const ivf_flat_naive_key&) const = default;
};

template <typename IdxT>
auto make_ivf_flat_naive_key(const AnnIvfFlatInputs<IdxT>& p) -> ivf_flat_naive_key<IdxT>
{
  return ivf_flat_naive_key<IdxT>{p.num_queries, p.num_db_vecs, p.dim, p.k, p.metric};
}

// Defined after `inputs` so the caches skip single-use keys and evict on last use.
template <typename IdxT>
auto ivf_flat_build_key_uses(const ivf_flat_build_key<IdxT>& key) -> size_t;
template <typename IdxT>
auto ivf_flat_naive_key_uses(const ivf_flat_naive_key<IdxT>& key) -> size_t;

template <typename T, typename DataT, typename IdxT>
class AnnIVFFlatTest : public ::testing::TestWithParam<AnnIvfFlatInputs<IdxT>> {
 public:
  AnnIVFFlatTest()
    : stream_(raft::resource::get_cuda_stream(handle_)),
      ps(::testing::TestWithParam<AnnIvfFlatInputs<IdxT>>::GetParam()),
      database(0, stream_),
      search_queries(0, stream_)
  {
  }

  void testIVFFlat()
  {
    size_t queries_size = ps.num_queries * ps.k;
    std::vector<IdxT> indices_ivfflat(queries_size);
    std::vector<T> distances_ivfflat(queries_size);

    if (ps.kernel_copy_overlapping) {
      size_t n_streams = 1;
      raft::resource::set_cuda_stream_pool(handle_,
                                           std::make_shared<rmm::cuda_stream_pool>(n_streams));
    }

    auto naive_ref              = get_naive_reference(/*filtered=*/false);
    const auto& indices_naive   = naive_ref->indices;
    const auto& distances_naive = naive_ref->distances;

    {
      // unless something is really wrong with clustering, this could serve as a lower bound on
      // recall
      double min_recall = static_cast<double>(ps.nprobe) / static_cast<double>(ps.nlist);

      rmm::device_uvector<T> distances_ivfflat_dev(queries_size, stream_);
      rmm::device_uvector<IdxT> indices_ivfflat_dev(queries_size, stream_);

      {
        cuvs::neighbors::ivf_flat::search_params search_params;
        search_params.n_probes = ps.nprobe;

        // A case with the build_key of a cached case searches the cached indexes; these passed all
        // the checks that do not depend on the search parameters.
        if (!cached_) { ASSERT_NO_FATAL_FAILURE(buildIndexes()); }
        const auto& index_loaded = cached_ ? cached_->loaded : *loaded_;

        auto search_queries_view = raft::make_device_matrix_view<const DataT, IdxT>(
          search_queries.data(), ps.num_queries, ps.dim);
        auto indices_out_view = raft::make_device_matrix_view<IdxT, IdxT>(
          indices_ivfflat_dev.data(), ps.num_queries, ps.k);
        auto dists_out_view = raft::make_device_matrix_view<T, IdxT>(
          distances_ivfflat_dev.data(), ps.num_queries, ps.k);
        cuvs::neighbors::ivf_flat::search(handle_,
                                          search_params,
                                          index_loaded,
                                          search_queries_view,
                                          indices_out_view,
                                          dists_out_view);

        raft::update_host(
          distances_ivfflat.data(), distances_ivfflat_dev.data(), queries_size, stream_);
        raft::update_host(
          indices_ivfflat.data(), indices_ivfflat_dev.data(), queries_size, stream_);
        raft::resource::sync_stream(handle_);

        // Keep `loaded_` for the cache only if it can be cached (see TearDown()).
        if (loaded_ && !cacheable(device_bytes(*loaded_))) { loaded_.reset(); }
      }
      float eps = std::is_same_v<DataT, half> ? 0.005 : 0.001;
      ASSERT_TRUE(eval_neighbours(indices_naive,
                                  indices_ivfflat,
                                  distances_naive,
                                  distances_ivfflat,
                                  ps.num_queries,
                                  ps.k,
                                  eps,
                                  min_recall));
    }
  }

  /**
   * Trains the index of the case (`trained_`), adds the database to a copy of it with two calls to
   * `extend`, round-trips that through a file (`loaded_`) and checks the result. Skipped if the
   * case reuses the indexes of an earlier case with the same build_key.
   */
  void buildIndexes()
  {
    cuvs::neighbors::ivf_flat::index_params index_params;
    index_params.n_lists          = ps.nlist;
    index_params.metric           = ps.metric;
    index_params.adaptive_centers = ps.adaptive_centers;

    index_params.add_data_on_build        = false;
    index_params.kmeans_trainset_fraction = 0.5;
    index_params.metric_arg               = 0;

    auto& idx = trained_.emplace(handle_, index_params, ps.dim);
    cuvs::neighbors::ivf_flat::index<DataT, IdxT> index_2(handle_, index_params, ps.dim);

    if (!ps.host_dataset) {
      auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
        (const DataT*)database.data(), ps.num_db_vecs, ps.dim);
      idx                 = cuvs::neighbors::ivf_flat::build(handle_, index_params, database_view);
      auto vector_indices = raft::make_device_vector<IdxT, IdxT>(handle_, ps.num_db_vecs);
      raft::linalg::map_offset(handle_, vector_indices.view(), raft::identity_op{});

      IdxT half_of_data = ps.num_db_vecs / 2;

      auto half_of_data_view = raft::make_device_matrix_view<const DataT, IdxT>(
        (const DataT*)database.data(), half_of_data, ps.dim);

      const std::optional<raft::device_vector_view<const IdxT, IdxT>> no_opt = std::nullopt;
      index_2 = cuvs::neighbors::ivf_flat::extend(handle_, half_of_data_view, no_opt, idx);

      auto new_half_of_data_view = raft::make_device_matrix_view<const DataT, IdxT>(
        database.data() + half_of_data * ps.dim, IdxT(ps.num_db_vecs) - half_of_data, ps.dim);

      auto new_half_of_data_indices_view = raft::make_device_vector_view<const IdxT, IdxT>(
        vector_indices.data_handle() + half_of_data, IdxT(ps.num_db_vecs) - half_of_data);

      cuvs::neighbors::ivf_flat::extend(
        handle_,
        new_half_of_data_view,
        std::make_optional<raft::device_vector_view<const IdxT, IdxT>>(
          new_half_of_data_indices_view),
        &index_2);
    } else {
      auto host_database = raft::make_host_matrix<DataT, IdxT>(ps.num_db_vecs, ps.dim);
      raft::copy(host_database.data_handle(), database.data(), ps.num_db_vecs * ps.dim, stream_);
      idx = ivf_flat::build(handle_, index_params, raft::make_const_mdspan(host_database.view()));

      auto vector_indices = raft::make_host_vector<IdxT>(handle_, ps.num_db_vecs);
      std::iota(vector_indices.data_handle(), vector_indices.data_handle() + ps.num_db_vecs, 0);

      IdxT half_of_data = ps.num_db_vecs / 2;

      auto half_of_data_view = raft::make_host_matrix_view<const DataT, IdxT>(
        (const DataT*)host_database.data_handle(), half_of_data, ps.dim);

      const std::optional<raft::host_vector_view<const IdxT, IdxT>> no_opt = std::nullopt;
      index_2 = ivf_flat::extend(handle_, half_of_data_view, no_opt, idx);

      auto new_half_of_data_view = raft::make_host_matrix_view<const DataT, IdxT>(
        host_database.data_handle() + half_of_data * ps.dim,
        IdxT(ps.num_db_vecs) - half_of_data,
        ps.dim);
      auto new_half_of_data_indices_view = raft::make_host_vector_view<const IdxT, IdxT>(
        vector_indices.data_handle() + half_of_data, IdxT(ps.num_db_vecs) - half_of_data);
      ivf_flat::extend(
        handle_,
        new_half_of_data_view,
        std::make_optional<raft::host_vector_view<const IdxT, IdxT>>(new_half_of_data_indices_view),
        &index_2);
    }

    tmp_index_file index_file;
    cuvs::neighbors::ivf_flat::serialize(handle_, index_file.filename, index_2);
    auto& index_loaded = loaded_.emplace(handle_);
    cuvs::neighbors::ivf_flat::deserialize(handle_, index_file.filename, &index_loaded);
    ASSERT_EQ(index_2.size(), index_loaded.size());

    // Test the centroid invariants
    if (index_2.adaptive_centers()) {
      // The centers must be up-to-date with the corresponding data. Compute all list means in
      // one kernel launch and read them back with list_sizes and centers in a single sync.
      rmm::device_uvector<float> centroids(size_t{index_2.n_lists()} * ps.dim, stream_);
      if (index_2.n_lists() > 0 && ps.dim > 0) {
        constexpr uint32_t kBlockSize = 256;
        dim3 grid(raft::ceildiv(static_cast<uint32_t>(ps.dim), kBlockSize), index_2.n_lists());
        compute_list_means_kernel<DataT, IdxT>
          <<<grid, kBlockSize, 0, stream_.get()>>>(database.data(),
                                                   index_2.list_sizes().data_handle(),
                                                   index_2.inds_ptrs().data_handle(),
                                                   index_2.n_lists(),
                                                   static_cast<uint32_t>(ps.dim),
                                                   centroids.data());
        RAFT_CUDA_TRY(cudaPeekAtLastError());
      }
      std::vector<uint32_t> list_sizes(index_2.n_lists());
      std::vector<float> centers_host(centroids.size());
      std::vector<float> centroids_host(centroids.size());
      raft::copy(list_sizes.data(), index_2.list_sizes().data_handle(), index_2.n_lists(), stream_);
      raft::copy(
        centers_host.data(), index_2.centers().data_handle(), centers_host.size(), stream_);
      raft::copy(centroids_host.data(), centroids.data(), centroids_host.size(), stream_);
      raft::resource::sync_stream(handle_);
      cuvs::CompareApprox<float> eq_compare(0.001);
      for (uint32_t l = 0; l < index_2.n_lists(); l++) {
        if (list_sizes[l] == 0) continue;
        for (IdxT j = 0; j < ps.dim; j++) {
          float expected = centers_host[ps.dim * l + j];
          float actual   = centroids_host[ps.dim * l + j];
          ASSERT_TRUE(eq_compare(expected, actual))
            << "actual=" << actual << " != expected=" << expected << " @" << j << " (list " << l
            << ")";
        }
      }
    } else {
      // The centers must be immutable
      ASSERT_TRUE(cuvs::devArrMatch(index_2.centers().data_handle(),
                                    idx.centers().data_handle(),
                                    index_2.centers().size(),
                                    cuvs::Compare<float>(),
                                    stream_.get()));
    }
  }

  void testPacker()
  {
    // The packer checks depend only on the build_key; they passed for the cached indexes.
    if (cached_) { return; }

    // The reference: all database rows added to an empty, trained index with `extend`.
    std::optional<index<DataT, IdxT>> own_extend_index;
    if (ps.independent_builds) {
      ivf_flat::index_params index_params;
      index_params.n_lists          = ps.nlist;
      index_params.metric           = ps.metric;
      index_params.adaptive_centers = false;

      index_params.add_data_on_build        = false;
      index_params.kmeans_trainset_fraction = 1.0;
      index_params.metric_arg               = 0;

      auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
        (const DataT*)database.data(), ps.num_db_vecs, ps.dim);

      auto trained_index = ivf_flat::build(handle_, index_params, database_view);

      const std::optional<raft::device_vector_view<const IdxT, IdxT>> no_opt = std::nullopt;
      own_extend_index.emplace(ivf_flat::extend(handle_, database_view, no_opt, trained_index));
    }
    const auto& extend_index = own_extend_index ? *own_extend_index : full_index();

    auto list_sizes = raft::make_host_vector<uint32_t>(extend_index.n_lists());
    raft::update_host(list_sizes.data_handle(),
                      extend_index.list_sizes().data_handle(),
                      extend_index.n_lists(),
                      stream_);
    raft::resource::sync_stream(handle_);

    // An empty index of the same shape to pack the flat codes into.
    index<DataT, IdxT> idx(
      handle_, extend_index.metric(), extend_index.n_lists(), false, false, extend_index.dim());
    ivf_flat::helpers::reset_index(handle_, &idx);

    auto& lists = idx.lists();

    // conservative memory allocation for codepacking
    auto list_device_spec = list_spec<uint32_t, DataT, IdxT>{idx.dim(), false};

    for (uint32_t label = 0; label < idx.n_lists(); label++) {
      uint32_t list_size = list_sizes.data_handle()[label];

      ivf::resize_list(handle_, lists[label], list_device_spec, list_size, 0);
    }

    ivf_flat::helpers::recompute_internal_state(handle_, &idx);

    using interleaved_group = raft::Pow2<kIndexGroupSize>;

    // The checks of all lists are counted on the device and read back at once after the loop, so
    // that the loop does not synchronize the stream. Per list: the number of elements of the
    // interleaved data that hold a component of a row (`kMasked`), and the numbers of mismatches of
    // the packed data (`kPackMismatches`) and of the unpacked rows (`kUnpackMismatches`).
    enum : uint32_t { kMasked = 0, kPackMismatches, kUnpackMismatches, kNumCounts };
    auto counts = raft::make_device_matrix<uint32_t, uint32_t>(handle_, idx.n_lists(), kNumCounts);
    RAFT_CUDA_TRY(
      cudaMemsetAsync(counts.data_handle(), 0, counts.size() * sizeof(uint32_t), stream_.get()));

    uint32_t max_list_size =
      *std::max_element(list_sizes.data_handle(), list_sizes.data_handle() + list_sizes.extent(0));
    std::vector<uint32_t> list_offsets_host(idx.n_lists() + 1, 0);
    for (uint32_t label = 0; label < idx.n_lists(); label++) {
      list_offsets_host[label + 1] = list_offsets_host[label] + list_sizes.data_handle()[label];
    }
    const uint32_t total_rows = list_offsets_host.back();

    if (total_rows > 0) {
      auto list_offsets_dev =
        raft::make_device_vector<uint32_t, uint32_t>(handle_, idx.n_lists() + 1);
      raft::copy(list_offsets_dev.data_handle(),
                 list_offsets_host.data(),
                 list_offsets_host.size(),
                 stream_);

      // Cap staging to ~16 MiB across flat + unpacked buffers so peak RMM stays bounded on large
      // dims.
      constexpr size_t kMaxStagingBytes = size_t{16} << 20;
      const size_t row_bytes       = std::max<size_t>(1, size_t{2} * idx.dim() * sizeof(DataT));
      const uint32_t batch_row_cap = std::min<uint32_t>(
        total_rows,
        std::max<uint32_t>(max_list_size, static_cast<uint32_t>(kMaxStagingBytes / row_bytes)));

      auto flat_codes =
        raft::make_device_matrix<DataT, uint32_t>(handle_, batch_row_cap, idx.dim());
      auto unpacked_flat_codes =
        raft::make_device_matrix<DataT, uint32_t>(handle_, batch_row_cap, idx.dim());

      constexpr uint32_t kBlockSize = 256;
      const uint32_t gather_grid_x  = std::min<uint32_t>(64u, raft::ceildiv(idx.dim(), kBlockSize));

      uint32_t batch_begin = 0;
      while (batch_begin < idx.n_lists()) {
        const uint32_t batch_row_start = list_offsets_host[batch_begin];
        uint32_t batch_end             = batch_begin;
        uint32_t batch_max_list        = 0;
        while (batch_end < idx.n_lists()) {
          const uint32_t next_rows = list_offsets_host[batch_end + 1] - batch_row_start;
          if (batch_end > batch_begin && next_rows > batch_row_cap) { break; }
          batch_max_list = std::max(batch_max_list, list_sizes.data_handle()[batch_end]);
          ++batch_end;
        }
        const uint32_t n_batch_lists = batch_end - batch_begin;
        const uint32_t batch_rows    = list_offsets_host[batch_end] - batch_row_start;

        if (batch_rows > 0) {
          dim3 gather_grid(gather_grid_x, std::min<uint32_t>(n_batch_lists, 65535u));
          gather_lists_batch_kernel<DataT, IdxT>
            <<<gather_grid, kBlockSize, 0, stream_.get()>>>(database.data(),
                                                            extend_index.list_sizes().data_handle(),
                                                            list_offsets_dev.data_handle(),
                                                            extend_index.inds_ptrs().data_handle(),
                                                            batch_begin,
                                                            n_batch_lists,
                                                            batch_row_start,
                                                            idx.dim(),
                                                            flat_codes.data_handle());
          RAFT_CUDA_TRY(cudaPeekAtLastError());

          for (uint32_t label = batch_begin; label < batch_end; label++) {
            uint32_t list_size = list_sizes.data_handle()[label];
            if (list_size == 0) { continue; }
            const size_t elem_off =
              static_cast<size_t>(list_offsets_host[label] - batch_row_start) * idx.dim();
            auto& list_data      = lists[label]->data;
            auto flat_codes_view = raft::make_device_matrix_view<DataT, uint32_t>(
              flat_codes.data_handle() + elem_off, list_size, idx.dim());
            auto unpacked_flat_codes_view = raft::make_device_matrix_view<DataT, uint32_t>(
              unpacked_flat_codes.data_handle() + elem_off, list_size, idx.dim());

            helpers::codepacker::pack(
              handle_, make_const_mdspan(flat_codes_view), idx.veclen(), 0, list_data.view());
            helpers::codepacker::unpack(
              handle_, list_data.view(), idx.veclen(), 0, unpacked_flat_codes_view);
          }

          const uint32_t unpack_grid_x =
            std::min<uint32_t>(64u, raft::ceildiv(batch_max_list * idx.dim(), kBlockSize));
          dim3 unpack_grid(unpack_grid_x, std::min<uint32_t>(n_batch_lists, 65535u));
          check_unpacked_batch_kernel<DataT>
            <<<unpack_grid, kBlockSize, 0, stream_.get()>>>(flat_codes.data_handle(),
                                                            unpacked_flat_codes.data_handle(),
                                                            extend_index.list_sizes().data_handle(),
                                                            list_offsets_dev.data_handle(),
                                                            batch_begin,
                                                            n_batch_lists,
                                                            batch_row_start,
                                                            idx.dim(),
                                                            kNumCounts,
                                                            kUnpackMismatches,
                                                            counts.data_handle());
          RAFT_CUDA_TRY(cudaPeekAtLastError());
        }
        batch_begin = batch_end;
      }

      const uint32_t max_padded_elems = interleaved_group::roundUp(max_list_size) * idx.dim();
      const uint32_t packed_grid_x =
        std::min<uint32_t>(64u, raft::ceildiv(max_padded_elems, kBlockSize));
      dim3 packed_grid(packed_grid_x, std::min<uint32_t>(idx.n_lists(), 65535u));
      check_packed_lists_kernel<DataT><<<packed_grid, kBlockSize, 0, stream_.get()>>>(
        idx.data_ptrs().data_handle(),
        extend_index.data_ptrs().data_handle(),
        extend_index.list_sizes().data_handle(),
        idx.n_lists(),
        idx.dim(),
        raft::util::FastIntDiv<int32_t>(static_cast<int32_t>(idx.veclen())),
        kNumCounts,
        kMasked,
        kPackMismatches,
        counts.data_handle());
      RAFT_CUDA_TRY(cudaPeekAtLastError());
    }

    auto counts_host = raft::make_host_matrix<uint32_t, uint32_t>(idx.n_lists(), kNumCounts);
    raft::copy(counts_host.data_handle(), counts.data_handle(), counts.size(), stream_);
    raft::resource::sync_stream(handle_);

    for (uint32_t label = 0; label < idx.n_lists(); label++) {
      uint32_t list_size = list_sizes.data_handle()[label];

      if (list_size > 0) {
        ASSERT_EQ(uint64_t{counts_host(label, kMasked)}, uint64_t{list_size} * uint64_t(ps.dim))
          << "wrong number of masked elements in list " << label;
        ASSERT_EQ(counts_host(label, kPackMismatches), 0u)
          << "packed data of list " << label << " differs from the data added with extend";
        ASSERT_EQ(counts_host(label, kUnpackMismatches), 0u)
          << "unpacked rows of list " << label << " differ from the rows that were packed";
      }
    }
  }

  void testFilter()
  {
    size_t queries_size = ps.num_queries * ps.k;
    std::vector<IdxT> indices_ivfflat(queries_size);
    std::vector<T> distances_ivfflat(queries_size);

    auto naive_ref              = get_naive_reference(/*filtered=*/true);
    const auto& indices_naive   = naive_ref->indices;
    const auto& distances_naive = naive_ref->distances;

    {
      // unless something is really wrong with clustering, this could serve as a lower bound on
      // recall
      double min_recall = static_cast<double>(ps.nprobe) / static_cast<double>(ps.nlist);

      auto distances_ivfflat_dev = raft::make_device_matrix<T, IdxT>(handle_, ps.num_queries, ps.k);
      auto indices_ivfflat_dev =
        raft::make_device_matrix<IdxT, IdxT>(handle_, ps.num_queries, ps.k);

      {
        ivf_flat::search_params search_params;
        search_params.n_probes = ps.nprobe;

        // Create IVF Flat index. By default, reuse the index trained by testIVFFlat, extended with
        // the whole database: that is what `build` with `add_data_on_build = true` does.
        std::optional<ivf_flat::index<DataT, IdxT>> own_index;
        if (ps.independent_builds) {
          ivf_flat::index_params index_params;
          index_params.n_lists          = ps.nlist;
          index_params.metric           = ps.metric;
          index_params.adaptive_centers = ps.adaptive_centers;

          index_params.add_data_on_build        = true;
          index_params.kmeans_trainset_fraction = 0.5;
          index_params.metric_arg               = 0;

          auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
            (const DataT*)database.data(), ps.num_db_vecs, ps.dim);
          own_index.emplace(ivf_flat::build(handle_, index_params, database_view));
        }
        const auto& index = own_index ? *own_index : full_index();

        // Create Bitset filter
        auto removed_indices =
          raft::make_device_vector<IdxT, int64_t>(handle_, test_ivf_sample_filter::offset);
        raft::linalg::map_offset(handle_, removed_indices.view(), raft::identity_op{});

        cuvs::core::bitset<std::uint32_t, IdxT> removed_indices_bitset(
          handle_, removed_indices.view(), ps.num_db_vecs);
        auto bitset_filter_obj =
          cuvs::neighbors::filtering::bitset_filter(removed_indices_bitset.view());

        // Search with the filter
        auto search_queries_view = raft::make_device_matrix_view<const DataT, IdxT>(
          search_queries.data(), ps.num_queries, ps.dim);
        ivf_flat::search(handle_,
                         search_params,
                         index,
                         search_queries_view,
                         indices_ivfflat_dev.view(),
                         distances_ivfflat_dev.view(),
                         bitset_filter_obj);

        raft::update_host(
          distances_ivfflat.data(), distances_ivfflat_dev.data_handle(), queries_size, stream_);
        raft::update_host(
          indices_ivfflat.data(), indices_ivfflat_dev.data_handle(), queries_size, stream_);
        raft::resource::sync_stream(handle_);
      }
      float eps = std::is_same_v<DataT, half> ? 0.005 : 0.001;
      ASSERT_TRUE(eval_neighbours(indices_naive,
                                  indices_ivfflat,
                                  distances_naive,
                                  distances_ivfflat,
                                  ps.num_queries,
                                  ps.k,
                                  eps,
                                  min_recall));
    }
  }

  void SetUp() override
  {
    database.resize(ps.num_db_vecs * ps.dim, stream_);
    search_queries.resize(ps.num_queries * ps.dim, stream_);

    raft::random::RngState r(1234ULL);
    if constexpr (std::is_same_v<DataT, float> || std::is_same_v<DataT, half>) {
      raft::random::uniform(
        handle_, r, database.data(), ps.num_db_vecs * ps.dim, DataT(0.1), DataT(2.0));
      raft::random::uniform(
        handle_, r, search_queries.data(), ps.num_queries * ps.dim, DataT(0.1), DataT(2.0));
    } else {
      raft::random::uniformInt(
        handle_, r, database.data(), ps.num_db_vecs * ps.dim, DataT(1), DataT(20));
      raft::random::uniformInt(
        handle_, r, search_queries.data(), ps.num_queries * ps.dim, DataT(1), DataT(20));
    }
    raft::resource::sync_stream(handle_);

    if (!ps.independent_builds) {
      auto key = make_ivf_flat_build_key(ps);
      auto it  = std::find_if(index_cache_.begin(), index_cache_.end(), [&key](const auto& entry) {
        return entry->key == key;
      });
      if (it != index_cache_.end()) {
        cached_ = *it;
        // Mark the entry as the most recently used one.
        std::rotate(index_cache_.begin(), it, std::next(it));
      }
    }
  }

  void TearDown() override
  {
    raft::resource::sync_stream(handle_);
    if (cached_) {
      auto key = make_ivf_flat_build_key(ps);
      cached_.reset();
      auto it = std::find_if(index_cache_.begin(), index_cache_.end(), [&key](const auto& entry) {
        return entry->key == key;
      });
      if (it != index_cache_.end() && (*it)->remaining_uses > 0 && --(*it)->remaining_uses == 0) {
        index_cache_.erase(it);
      }
    } else if (loaded_.has_value() && full_.has_value() && !::testing::Test::HasFailure()) {
      // Only indexes that passed all checks are cached.
      cacheIndexes();
    }
    database.resize(0, stream_);
    search_queries.resize(0, stream_);
  }

  static void TearDownTestSuite()
  {
    index_cache_.clear();
    naive_cache_.clear();
  }

 private:
  using build_key = ivf_flat_build_key<IdxT>;

  /** The indexes of a case that passed all checks. They are not modified after construction. */
  struct built_indexes {
    build_key key;
    /** See `loaded_`. */
    index<DataT, IdxT> loaded;
    /** See `full_index()`. */
    index<DataT, IdxT> full;
    size_t bytes;
    size_t remaining_uses;
  };

  /** Host-side brute-force reference shared across cases with the same naive_key. */
  struct naive_reference {
    ivf_flat_naive_key<IdxT> key;
    bool filtered;
    std::vector<IdxT> indices;
    std::vector<T> distances;
    size_t remaining_uses;
  };

  /**
   * Reuse-aware LRU cache of the indexes of earlier cases. Only keys that repeat in `inputs`
   * are cached, and entries are evicted immediately after their final use, preventing dead
   * single-use entries from evicting repeated keys or inflating peak RMM during high-dim cases.
   * Holds at most kIndexCacheBytes of device memory and is cleared in TearDownTestSuite().
   */
  static constexpr size_t kIndexCacheBytes = size_t{128} << 20;
  inline static std::vector<std::shared_ptr<built_indexes>> index_cache_;
  inline static std::vector<std::shared_ptr<naive_reference>> naive_cache_;

  auto get_naive_reference(bool filtered) -> std::shared_ptr<const naive_reference>
  {
    const auto key  = make_ivf_flat_naive_key(ps);
    const auto uses = ivf_flat_naive_key_uses(key);
    if (uses > 1) {
      auto it =
        std::find_if(naive_cache_.begin(), naive_cache_.end(), [&key, filtered](const auto& e) {
          return e->key == key && e->filtered == filtered;
        });
      if (it != naive_cache_.end()) {
        std::shared_ptr<const naive_reference> ref = *it;
        if ((*it)->remaining_uses > 0 && --(*it)->remaining_uses == 0) { naive_cache_.erase(it); }
        return ref;
      }
    }

    const size_t queries_size = static_cast<size_t>(ps.num_queries) * ps.k;
    auto ref                  = std::make_shared<naive_reference>(naive_reference{key,
                                                                 filtered,
                                                                 std::vector<IdxT>(queries_size),
                                                                 std::vector<T>(queries_size),
                                                                 uses > 1 ? uses - 1 : 0});
    rmm::device_uvector<T> distances_naive_dev(queries_size, stream_);
    rmm::device_uvector<IdxT> indices_naive_dev(queries_size, stream_);
    const DataT* db_ptr =
      filtered ? database.data() + test_ivf_sample_filter::offset * ps.dim : database.data();
    const IdxT db_rows =
      filtered ? ps.num_db_vecs - test_ivf_sample_filter::offset : ps.num_db_vecs;
    const bool bf_metric = ps.metric == cuvs::distance::DistanceType::L2Expanded ||
                           ps.metric == cuvs::distance::DistanceType::L2SqrtExpanded ||
                           ps.metric == cuvs::distance::DistanceType::InnerProduct ||
                           ps.metric == cuvs::distance::DistanceType::CosineExpanded;
    if constexpr (std::is_same_v<T, float> && std::is_same_v<IdxT, int64_t>) {
      if (bf_metric) {
        cuvs::neighbors::brute_force::index_params bf_ip;
        bf_ip.metric = ps.metric;
        cuvs::neighbors::brute_force::search_params bf_sp;
        if constexpr (std::is_same_v<DataT, float> || std::is_same_v<DataT, half>) {
          auto bf_db_view = raft::make_device_matrix_view<const DataT, int64_t, raft::row_major>(
            db_ptr, static_cast<int64_t>(db_rows), static_cast<int64_t>(ps.dim));
          auto bf_index  = cuvs::neighbors::brute_force::build(handle_, bf_ip, bf_db_view);
          auto bf_q_view = raft::make_device_matrix_view<const DataT, int64_t, raft::row_major>(
            search_queries.data(),
            static_cast<int64_t>(ps.num_queries),
            static_cast<int64_t>(ps.dim));
          auto bf_idx_view = raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
            indices_naive_dev.data(),
            static_cast<int64_t>(ps.num_queries),
            static_cast<int64_t>(ps.k));
          auto bf_dist_view = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
            distances_naive_dev.data(),
            static_cast<int64_t>(ps.num_queries),
            static_cast<int64_t>(ps.k));
          cuvs::neighbors::brute_force::search(
            handle_, bf_sp, bf_index, bf_q_view, bf_idx_view, bf_dist_view);
        } else {
          // Cast integral inputs with plain static_cast<float> to match naive_distance.
          const int64_t db_elems = static_cast<int64_t>(db_rows) * static_cast<int64_t>(ps.dim);
          rmm::device_uvector<float> db_f(db_elems, stream_);
          raft::linalg::map(handle_,
                            raft::make_device_vector_view<float, int64_t>(db_f.data(), db_elems),
                            raft::cast_op<float>{},
                            raft::make_device_vector_view<const DataT, int64_t>(db_ptr, db_elems));
          auto bf_db_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
            db_f.data(), static_cast<int64_t>(db_rows), static_cast<int64_t>(ps.dim));
          auto bf_index = cuvs::neighbors::brute_force::build(handle_, bf_ip, bf_db_view);

          constexpr size_t kMaxQueryCastBytes = size_t{16} << 20;
          const int64_t q_batch_max           = std::max<int64_t>(
            1, static_cast<int64_t>(kMaxQueryCastBytes / (size_t(ps.dim) * sizeof(float))));
          const int64_t q_batch_rows =
            std::min<int64_t>(static_cast<int64_t>(ps.num_queries), q_batch_max);
          rmm::device_uvector<float> q_f(q_batch_rows * static_cast<int64_t>(ps.dim), stream_);
          for (int64_t q_off = 0; q_off < static_cast<int64_t>(ps.num_queries);
               q_off += q_batch_rows) {
            const int64_t cur_q =
              std::min<int64_t>(q_batch_rows, static_cast<int64_t>(ps.num_queries) - q_off);
            const int64_t q_elems = cur_q * static_cast<int64_t>(ps.dim);
            raft::linalg::map(handle_,
                              raft::make_device_vector_view<float, int64_t>(q_f.data(), q_elems),
                              raft::cast_op<float>{},
                              raft::make_device_vector_view<const DataT, int64_t>(
                                search_queries.data() + q_off * ps.dim, q_elems));
            auto bf_q_view = raft::make_device_matrix_view<const float, int64_t, raft::row_major>(
              q_f.data(), cur_q, static_cast<int64_t>(ps.dim));
            auto bf_idx_view = raft::make_device_matrix_view<int64_t, int64_t, raft::row_major>(
              indices_naive_dev.data() + q_off * ps.k, cur_q, static_cast<int64_t>(ps.k));
            auto bf_dist_view = raft::make_device_matrix_view<float, int64_t, raft::row_major>(
              distances_naive_dev.data() + q_off * ps.k, cur_q, static_cast<int64_t>(ps.k));
            cuvs::neighbors::brute_force::search(
              handle_, bf_sp, bf_index, bf_q_view, bf_idx_view, bf_dist_view);
          }
        }
      } else {
        cuvs::neighbors::naive_knn<T, DataT, IdxT>(handle_,
                                                   distances_naive_dev.data(),
                                                   indices_naive_dev.data(),
                                                   search_queries.data(),
                                                   db_ptr,
                                                   ps.num_queries,
                                                   db_rows,
                                                   ps.dim,
                                                   ps.k,
                                                   ps.metric);
      }
    } else {
      cuvs::neighbors::naive_knn<T, DataT, IdxT>(handle_,
                                                 distances_naive_dev.data(),
                                                 indices_naive_dev.data(),
                                                 search_queries.data(),
                                                 db_ptr,
                                                 ps.num_queries,
                                                 db_rows,
                                                 ps.dim,
                                                 ps.k,
                                                 ps.metric);
    }
    if (filtered) {
      raft::linalg::addScalar(indices_naive_dev.data(),
                              indices_naive_dev.data(),
                              IdxT(test_ivf_sample_filter::offset),
                              queries_size,
                              stream_.get());
    }
    raft::update_host(ref->distances.data(), distances_naive_dev.data(), queries_size, stream_);
    raft::update_host(ref->indices.data(), indices_naive_dev.data(), queries_size, stream_);
    raft::resource::sync_stream(handle_);

    if (uses > 1) { naive_cache_.push_back(ref); }
    return ref;
  }

  static auto device_bytes(const index<DataT, IdxT>& idx) -> size_t
  {
    size_t bytes = idx.centers().size() * sizeof(float);
    for (const auto& list : idx.lists()) {
      if (list) { bytes += list->data_byte_size() + list->indices_capacity() * sizeof(IdxT); }
    }
    return bytes;
  }

  /** Whether a cache entry of two indexes of `index_bytes` each should be cached. */
  auto cacheable(size_t index_bytes) const -> bool
  {
    return !ps.independent_builds && ivf_flat_build_key_uses(make_ivf_flat_build_key(ps)) > 1 &&
           2 * index_bytes <= kIndexCacheBytes;
  }

  void cacheIndexes()
  {
    const auto key  = make_ivf_flat_build_key(ps);
    const auto uses = ivf_flat_build_key_uses(key);
    if (uses <= 1) { return; }
    size_t bytes = device_bytes(*loaded_) + device_bytes(*full_);
    if (bytes > kIndexCacheBytes) { return; }
    index_cache_.insert(index_cache_.begin(),
                        std::make_shared<built_indexes>(built_indexes{
                          key, std::move(*loaded_), std::move(*full_), bytes, uses - 1}));
    loaded_.reset();
    full_.reset();
    // Evict the least recently used entries that do not fit anymore.
    size_t total = 0;
    auto it      = index_cache_.begin();
    for (; it != index_cache_.end() && total + (*it)->bytes <= kIndexCacheBytes; ++it) {
      total += (*it)->bytes;
    }
    index_cache_.erase(it, index_cache_.end());
  }

  /**
   * The index trained by testIVFFlat (`trained_`), extended with the whole database at once. This
   * is what `build` with `add_data_on_build = true` produces: it trains the index and then extends
   * it with the dataset and no explicit indices.
   */
  auto full_index() -> const index<DataT, IdxT>&
  {
    if (cached_) { return cached_->full; }
    if (!full_) {
      RAFT_EXPECTS(trained_.has_value(),
                   "testIVFFlat() must run before testPacker() and testFilter()");
      auto database_view = raft::make_device_matrix_view<const DataT, IdxT>(
        (const DataT*)database.data(), ps.num_db_vecs, ps.dim);
      const std::optional<raft::device_vector_view<const IdxT, IdxT>> no_opt = std::nullopt;
      full_.emplace(ivf_flat::extend(handle_, database_view, no_opt, *trained_));
    }
    return *full_;
  }

  raft::resources handle_;
  cuda::stream_ref stream_;
  AnnIvfFlatInputs<IdxT> ps;
  rmm::device_uvector<DataT> database;
  rmm::device_uvector<DataT> search_queries;

  // The indexes of a case are built once and shared by its sub-tests (testIVFFlat, testPacker and
  // testFilter), unless they are reused from an earlier case with the same build_key (`cached_`).
  /** Trained, but empty (`add_data_on_build = false`); `extend` does not modify it. */
  std::optional<index<DataT, IdxT>> trained_;
  /** `trained_` extended with two halves of the database, serialized and deserialized. */
  std::optional<index<DataT, IdxT>> loaded_;
  /** See `full_index()`. */
  std::optional<index<DataT, IdxT>> full_;
  std::shared_ptr<const built_indexes> cached_;
};

const std::vector<AnnIvfFlatInputs<int64_t>> inputs = {
  // test various dims (aligned and not aligned to vector sizes)
  {1000, 10000, 1, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 2, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 2, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 3, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 3, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 4, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 4, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 5, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct, false},
  {1000, 10000, 5, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 8, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {1000, 10000, 8, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 5, 16, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded, false},
  // The same as the {5, CosineExpanded, false} entry above, but with independent_builds:
  // covers kmeans_trainset_fraction = 1 (testPacker) and add_data_on_build = true (testFilter).
  {1000,
   10000,
   5,
   16,
   40,
   1024,
   cuvs::distance::DistanceType::CosineExpanded,
   false,
   false,
   false,
   true},
  {1000, 10000, 8, 16, 40, 1024, cuvs::distance::DistanceType::L2SqrtExpanded, true},
  // The same as the {8, CosineExpanded, true} entry above, but with independent_builds.
  {1000,
   10000,
   8,
   16,
   40,
   1024,
   cuvs::distance::DistanceType::CosineExpanded,
   true,
   false,
   false,
   true},

  // test dims that do not fit into kernel shared memory limits
  {1000, 10000, 2048, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 2048, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 2049, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 2049, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 2050, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct, false},
  {1000, 10000, 2050, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  // TODO: Re-enable test after adjusting parameters for higher recall. See
  // https://github.com/NVIDIA/cuvs/issues/1091
  // {1000, 10000, 2051, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {1000, 10000, 2051, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 2052, 16, 40, 1024, cuvs::distance::DistanceType::InnerProduct, false},
  {1000, 10000, 2052, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 2053, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 2053, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 2056, 16, 40, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 10000, 2056, 16, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},

  // various random combinations
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::L2Expanded, false},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::CosineExpanded, false},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false},

  // host input data
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::L2Expanded, false, true},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::L2Expanded, false, true},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::L2Expanded, false, true},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::CosineExpanded, false, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false, true},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true},

  // // host input data with prefetching for kernel copy overlapping
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true, true},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true, true},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true, true},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::CosineExpanded, false, true, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true, true},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::L2Expanded, false, true, true},
  {10000, 131072, 8, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false, true, true},

  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {1000, 10000, 16, 10, 40, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {1000, 10000, 16, 10, 50, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::InnerProduct, false},
  {1000, 10000, 16, 10, 70, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::InnerProduct, true},
  {100, 10000, 16, 10, 20, 512, cuvs::distance::DistanceType::CosineExpanded, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {20, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, true},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::InnerProduct, false},
  {1000, 100000, 16, 10, 20, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {10000, 131072, 8, 10, 50, 1024, cuvs::distance::DistanceType::InnerProduct, true},
  {10000, 131072, 8, 10, 50, 1024, cuvs::distance::DistanceType::CosineExpanded, true},

  {1000, 10000, 4096, 20, 50, 1024, cuvs::distance::DistanceType::InnerProduct, false},
  {1000, 10000, 4096, 20, 50, 1024, cuvs::distance::DistanceType::CosineExpanded, false},

  // k = 512 exceeds warpsort::kMaxCapacity (256), which disables local top-k in the scan kernel
  {100, 10000, 16, 512, 512, 1024, cuvs::distance::DistanceType::CosineExpanded, false},
  {100, 10000, 16, 512, 512, 1024, cuvs::distance::DistanceType::InnerProduct, false},

  // test splitting the big query batches  (> max gridDim.y) into smaller batches
  {100000, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::InnerProduct, false},
  {100000, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::CosineExpanded, false},
  {1000000, 1024, 32, 10, 256, 256, cuvs::distance::DistanceType::InnerProduct, false},
  {1000000, 1024, 32, 10, 256, 256, cuvs::distance::DistanceType::CosineExpanded, false},
  {98306, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::InnerProduct, true},
  {98306, 1024, 32, 10, 64, 64, cuvs::distance::DistanceType::CosineExpanded, true},

  // test radix_sort for getting the cluster selection
  {1000,
   10000,
   16,
   10,
   raft::matrix::detail::select::warpsort::kMaxCapacity * 2,
   raft::matrix::detail::select::warpsort::kMaxCapacity * 4,
   cuvs::distance::DistanceType::L2Expanded,
   false},
  {1000,
   10000,
   16,
   10,
   raft::matrix::detail::select::warpsort::kMaxCapacity * 4,
   raft::matrix::detail::select::warpsort::kMaxCapacity * 4,
   cuvs::distance::DistanceType::InnerProduct,
   false},
  {1000,
   10000,
   16,
   10,
   raft::matrix::detail::select::warpsort::kMaxCapacity * 4,
   raft::matrix::detail::select::warpsort::kMaxCapacity * 4,
   cuvs::distance::DistanceType::CosineExpanded,
   false},

  // The following two test cases should show very similar recall.
  // num_queries, num_db_vecs, dim, k, nprobe, nlist, metric, adaptive_centers
  {20000, 8712, 3, 10, 51, 66, cuvs::distance::DistanceType::L2Expanded, false},
  {100000, 8712, 3, 10, 51, 66, cuvs::distance::DistanceType::L2Expanded, false}};

template <typename IdxT>
auto ivf_flat_build_key_uses(const ivf_flat_build_key<IdxT>& key) -> size_t
{
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    size_t count = 0;
    for (const auto& p : inputs) {
      if (!p.independent_builds && make_ivf_flat_build_key(p) == key) { ++count; }
    }
    return count;
  } else {
    return 2;
  }
}

template <typename IdxT>
auto ivf_flat_naive_key_uses(const ivf_flat_naive_key<IdxT>& key) -> size_t
{
  if constexpr (std::is_same_v<IdxT, int64_t>) {
    size_t count = 0;
    for (const auto& p : inputs) {
      if (make_ivf_flat_naive_key(p) == key) { ++count; }
    }
    return count;
  } else {
    return 2;
  }
}

}  // namespace cuvs::neighbors::ivf_flat
