/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <neighbors/mg/snmg.cuh>

namespace cuvs::neighbors::cagra::detail {

template <typename T, typename IdxT, typename AnnIndexT, typename RankUpdate>
void distribute_padded_dataset(
  const raft::resources& res,
  const cuvs::neighbors::mg_index<AnnIndexT, T, IdxT>& idx,
  cuvs::neighbors::device_padded_dataset_view<T, int64_t> padded_dataset,
  RankUpdate&& rank_update)
{
  auto padded_mds                 = cuvs::neighbors::dense_row_major_view(padded_dataset);
  auto stride                     = padded_mds.extent(1);
  const raft::resources& root_res = raft::resource::set_current_device_to_root_rank(res);
  auto padded_host =
    raft::make_host_matrix<T, int64_t, raft::row_major>(padded_mds.extent(0), padded_mds.extent(1));
  raft::copy(padded_host.data_handle(),
             padded_mds.data_handle(),
             padded_mds.size(),
             raft::resource::get_cuda_stream(root_res));
  raft::resource::sync_stream(root_res);

  int64_t offset = 0;
  for (int rank = 0; rank < idx.num_ranks_; rank++) {
    const raft::resources& dev_res = raft::resource::set_current_device_to_rank(res, rank);
    const auto& ann_if             = idx.ann_interfaces_[rank];
    RAFT_EXPECTS(ann_if.index_.has_value(), "MG CAGRA dataset distribution: missing rank index");
    int64_t rank_rows   = static_cast<int64_t>(ann_if.index_.value().size());
    int64_t rank_offset = (idx.mode_ == cuvs::neighbors::SHARDED) ? offset : 0;
    const T* rank_ptr   = padded_host.data_handle() + rank_offset * stride;
    auto rank_host_mds =
      raft::make_host_matrix_view<const T, int64_t, raft::row_major>(rank_ptr, rank_rows, stride);
    using padded_t = cuvs::neighbors::device_padded_dataset<T, int64_t>;
    auto rank_device_matrix =
      cuvs::neighbors::detail::make_dense_array<padded_t>(dev_res, rank_rows, padded_dataset.dim());
    raft::copy(dev_res,
               raft::make_device_matrix_view<T, int64_t>(
                 rank_device_matrix.data_handle(), rank_rows, stride),
               rank_host_mds);
    auto rank_device_padded = std::make_unique<padded_t>(std::move(rank_device_matrix));
    rank_update(dev_res, rank, std::move(rank_device_padded));
    if (idx.mode_ == cuvs::neighbors::SHARDED) { offset += rank_rows; }
  }
}

}  // namespace cuvs::neighbors::cagra::detail

#define CUVS_INST_MG_CAGRA(T, IdxT)                                                                \
  namespace cuvs::neighbors::cagra {                                                               \
  using namespace cuvs::neighbors;                                                                 \
  cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT> build(                 \
    const raft::resources& res,                                                                    \
    const mg_index_params<cagra::index_params>& index_params,                                      \
    cuvs::neighbors::host_standard_dataset_view<T, int64_t> index_dataset)                         \
  {                                                                                                \
    cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT> index(               \
      res, index_params.mode);                                                                     \
    cuvs::neighbors::snmg::detail::build(                                                          \
      res,                                                                                         \
      index,                                                                                       \
      static_cast<const cuvs::neighbors::index_params*>(&index_params),                            \
      cuvs::neighbors::dense_row_major_view(index_dataset));                                       \
    return index;                                                                                  \
  }                                                                                                \
                                                                                                   \
  cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT> build(                   \
    const raft::resources& res,                                                                    \
    const mg_index_params<cagra::index_params>& index_params,                                      \
    cuvs::neighbors::host_padded_dataset_view<T, int64_t> index_dataset)                           \
  {                                                                                                \
    cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT> index(                 \
      res, index_params.mode);                                                                     \
    cuvs::neighbors::snmg::detail::build(                                                          \
      res,                                                                                         \
      index,                                                                                       \
      static_cast<const cuvs::neighbors::index_params*>(&index_params),                            \
      cuvs::neighbors::dense_row_major_view(index_dataset));                                       \
    return index;                                                                                  \
  }                                                                                                \
                                                                                                   \
  auto update_dataset(                                                                             \
    const raft::resources& res,                                                                    \
    cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>&& idx,               \
    cuvs::neighbors::device_padded_dataset_view<T, int64_t> padded_dataset)                        \
    -> cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>                     \
  {                                                                                                \
    cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT> out(res, idx.mode_);   \
    out.ann_interfaces_.resize(idx.num_ranks_);                                                    \
    detail::distribute_padded_dataset(                                                             \
      res, idx, padded_dataset, [&](const raft::resources& dev_res, int rank, auto dataset) {      \
        auto& in_if     = idx.ann_interfaces_[rank];                                               \
        auto& out_if    = out.ann_interfaces_[rank];                                               \
        auto padded_idx = cuvs::neighbors::cagra::update_dataset(                                  \
          dev_res, std::move(in_if.index_.value()), dataset->view());                              \
        out_if.cagra_owned_padded_dataset_ = std::move(dataset);                                   \
        out_if.cagra_owned_standard_dataset_.reset();                                              \
        out_if.index_.emplace(std::move(padded_idx));                                              \
      });                                                                                          \
    return out;                                                                                    \
  }                                                                                                \
                                                                                                   \
  void update_dataset(                                                                             \
    const raft::resources& res,                                                                    \
    cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>& idx,                  \
    cuvs::neighbors::device_padded_dataset_view<T, int64_t> padded_dataset)                        \
  {                                                                                                \
    detail::distribute_padded_dataset(                                                             \
      res, idx, padded_dataset, [&](const raft::resources& dev_res, int rank, auto dataset) {      \
        auto& ann_if     = idx.ann_interfaces_[rank];                                              \
        auto& padded_idx = ann_if.index_.value();                                                  \
        padded_idx =                                                                               \
          cuvs::neighbors::cagra::update_dataset(dev_res, std::move(padded_idx), dataset->view()); \
        ann_if.cagra_owned_padded_dataset_ = std::move(dataset);                                   \
        ann_if.cagra_owned_standard_dataset_.reset();                                              \
      });                                                                                          \
  }                                                                                                \
                                                                                                   \
  void extend(const raft::resources& res,                                                          \
              cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>& index,      \
              cuvs::neighbors::host_padded_dataset_view<T, int64_t> new_vectors,                   \
              std::optional<raft::host_vector_view<const IdxT, int64_t>> new_indices)              \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::extend(                                                         \
      res, index, cuvs::neighbors::dense_row_major_view(new_vectors), new_indices);                \
  }                                                                                                \
                                                                                                   \
  void extend(const raft::resources& res,                                                          \
              cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>& index,    \
              cuvs::neighbors::host_standard_dataset_view<T, int64_t> new_vectors,                 \
              std::optional<raft::host_vector_view<const IdxT, int64_t>> new_indices)              \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::extend(                                                         \
      res, index, cuvs::neighbors::dense_row_major_view(new_vectors), new_indices);                \
  }                                                                                                \
                                                                                                   \
  void search(                                                                                     \
    const raft::resources& res,                                                                    \
    const cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>& index,          \
    const mg_search_params<cagra::search_params>& search_params,                                   \
    raft::host_matrix_view<const T, int64_t, row_major> queries,                                   \
    raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,                                 \
    raft::host_matrix_view<float, int64_t, row_major> distances)                                   \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::search(                                                         \
      res,                                                                                         \
      index,                                                                                       \
      static_cast<const cuvs::neighbors::search_params*>(&search_params),                          \
      queries,                                                                                     \
      neighbors,                                                                                   \
      distances);                                                                                  \
  }                                                                                                \
                                                                                                   \
  void search(                                                                                     \
    const raft::resources& res,                                                                    \
    const cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>& index,        \
    const mg_search_params<cagra::search_params>& search_params,                                   \
    raft::host_matrix_view<const T, int64_t, row_major> queries,                                   \
    raft::host_matrix_view<int64_t, int64_t, row_major> neighbors,                                 \
    raft::host_matrix_view<float, int64_t, row_major> distances)                                   \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::search(                                                         \
      res,                                                                                         \
      index,                                                                                       \
      static_cast<const cuvs::neighbors::search_params*>(&search_params),                          \
      queries,                                                                                     \
      neighbors,                                                                                   \
      distances);                                                                                  \
  }                                                                                                \
                                                                                                   \
  void search(                                                                                     \
    const raft::resources& res,                                                                    \
    const cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>& index,          \
    const mg_search_params<cagra::search_params>& search_params,                                   \
    raft::host_matrix_view<const T, int64_t, row_major> queries,                                   \
    raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,                                \
    raft::host_matrix_view<float, int64_t, row_major> distances)                                   \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::search(                                                         \
      res,                                                                                         \
      index,                                                                                       \
      static_cast<const cuvs::neighbors::search_params*>(&search_params),                          \
      queries,                                                                                     \
      neighbors,                                                                                   \
      distances);                                                                                  \
  }                                                                                                \
                                                                                                   \
  void search(                                                                                     \
    const raft::resources& res,                                                                    \
    const cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>& index,        \
    const mg_search_params<cagra::search_params>& search_params,                                   \
    raft::host_matrix_view<const T, int64_t, row_major> queries,                                   \
    raft::host_matrix_view<uint32_t, int64_t, row_major> neighbors,                                \
    raft::host_matrix_view<float, int64_t, row_major> distances)                                   \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::search(                                                         \
      res,                                                                                         \
      index,                                                                                       \
      static_cast<const cuvs::neighbors::search_params*>(&search_params),                          \
      queries,                                                                                     \
      neighbors,                                                                                   \
      distances);                                                                                  \
  }                                                                                                \
                                                                                                   \
  void serialize(                                                                                  \
    const raft::resources& res,                                                                    \
    const cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>& index,          \
    const std::string& filename)                                                                   \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::serialize(res, index, filename);                                \
  }                                                                                                \
                                                                                                   \
  void serialize(                                                                                  \
    const raft::resources& res,                                                                    \
    const cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>& index,        \
    const std::string& filename)                                                                   \
  {                                                                                                \
    cuvs::neighbors::snmg::detail::serialize(res, index, filename);                                \
  }                                                                                                \
                                                                                                   \
  void deserialize(const raft::resources& res,                                                     \
                   const std::string& filename,                                                    \
                   cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>* index) \
  {                                                                                                \
    *index =                                                                                       \
      cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>(res, filename);      \
  }                                                                                                \
                                                                                                   \
  void deserialize(                                                                                \
    const raft::resources& res,                                                                    \
    const std::string& filename,                                                                   \
    cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>* index)              \
  {                                                                                                \
    *index =                                                                                       \
      cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>(res, filename);    \
  }                                                                                                \
                                                                                                   \
  void distribute(                                                                                 \
    const raft::resources& res,                                                                    \
    const std::string& filename,                                                                   \
    cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>* index)              \
  {                                                                                                \
    auto idx =                                                                                     \
      cuvs::neighbors::mg_index<cagra::device_standard_index<T, IdxT>, T, IdxT>(res, REPLICATED);  \
    cuvs::neighbors::snmg::detail::deserialize_and_distribute(res, idx, filename);                 \
    *index = std::move(idx);                                                                       \
  }                                                                                                \
                                                                                                   \
  void distribute(const raft::resources& res,                                                      \
                  const std::string& filename,                                                     \
                  cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>* index)  \
  {                                                                                                \
    auto idx =                                                                                     \
      cuvs::neighbors::mg_index<cagra::device_padded_index<T, IdxT>, T, IdxT>(res, REPLICATED);    \
    cuvs::neighbors::snmg::detail::deserialize_and_distribute(res, idx, filename);                 \
    *index = std::move(idx);                                                                       \
  }                                                                                                \
  }                                                                                                \
  template CUVS_EXPORT cuvs::neighbors::                                                           \
    mg_index<cuvs::neighbors::cagra::device_standard_index<T, IdxT>, T, IdxT>::mg_index(           \
      const raft::resources&);                                                                     \
  template CUVS_EXPORT cuvs::neighbors::                                                           \
    mg_index<cuvs::neighbors::cagra::device_standard_index<T, IdxT>, T, IdxT>::mg_index(           \
      const raft::resources&, cuvs::neighbors::distribution_mode);                                 \
  template CUVS_EXPORT cuvs::neighbors::                                                           \
    mg_index<cuvs::neighbors::cagra::device_standard_index<T, IdxT>, T, IdxT>::mg_index(           \
      const raft::resources&, const std::string&);                                                 \
  template CUVS_EXPORT cuvs::neighbors::                                                           \
    mg_index<cuvs::neighbors::cagra::device_padded_index<T, IdxT>, T, IdxT>::mg_index(             \
      const raft::resources&);                                                                     \
  template CUVS_EXPORT cuvs::neighbors::                                                           \
    mg_index<cuvs::neighbors::cagra::device_padded_index<T, IdxT>, T, IdxT>::mg_index(             \
      const raft::resources&, cuvs::neighbors::distribution_mode);                                 \
  template CUVS_EXPORT cuvs::neighbors::                                                           \
    mg_index<cuvs::neighbors::cagra::device_padded_index<T, IdxT>, T, IdxT>::mg_index(             \
      const raft::resources&, const std::string&)

CUVS_INST_MG_CAGRA(float, uint32_t);
CUVS_INST_MG_CAGRA(half, uint32_t);
CUVS_INST_MG_CAGRA(int8_t, uint32_t);
CUVS_INST_MG_CAGRA(uint8_t, uint32_t);

#undef CUVS_INST_MG_CAGRA

#define CUVS_INST_MG_FLAT(T, IdxT)                                                               \
  namespace cuvs::neighbors::ivf_flat {                                                          \
  using namespace cuvs::neighbors;                                                               \
                                                                                                 \
  cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT> build(                            \
    const raft::resources& res,                                                                  \
    const mg_index_params<ivf_flat::index_params>& index_params,                                 \
    raft::host_matrix_view<const T, int64_t, row_major> index_dataset)                           \
  {                                                                                              \
    cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT> index(res, index_params.mode);  \
    cuvs::neighbors::snmg::detail::build(                                                        \
      res,                                                                                       \
      index,                                                                                     \
      static_cast<const cuvs::neighbors::index_params*>(&index_params),                          \
      index_dataset);                                                                            \
    return index;                                                                                \
  }                                                                                              \
                                                                                                 \
  void extend(const raft::resources& res,                                                        \
              cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT>& index,               \
              raft::host_matrix_view<const T, int64_t, row_major> new_vectors,                   \
              std::optional<raft::host_vector_view<const IdxT, int64_t>> new_indices)            \
  {                                                                                              \
    cuvs::neighbors::snmg::detail::extend(res, index, new_vectors, new_indices);                 \
  }                                                                                              \
                                                                                                 \
  void search(const raft::resources& res,                                                        \
              const cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT>& index,         \
              const mg_search_params<ivf_flat::search_params>& search_params,                    \
              raft::host_matrix_view<const T, int64_t, row_major> queries,                       \
              raft::host_matrix_view<IdxT, int64_t, row_major> neighbors,                        \
              raft::host_matrix_view<float, int64_t, row_major> distances)                       \
  {                                                                                              \
    cuvs::neighbors::snmg::detail::search(                                                       \
      res,                                                                                       \
      index,                                                                                     \
      static_cast<const cuvs::neighbors::search_params*>(&search_params),                        \
      queries,                                                                                   \
      neighbors,                                                                                 \
      distances);                                                                                \
  }                                                                                              \
                                                                                                 \
  void serialize(const raft::resources& res,                                                     \
                 const cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT>& index,      \
                 const std::string& filename)                                                    \
  {                                                                                              \
    cuvs::neighbors::snmg::detail::serialize(res, index, filename);                              \
  }                                                                                              \
                                                                                                 \
  template <>                                                                                    \
  CUVS_EXPORT cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT> deserialize<T, IdxT>( \
    const raft::resources& res, const std::string& filename)                                     \
  {                                                                                              \
    auto idx = cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT>(res, filename);      \
    return idx;                                                                                  \
  }                                                                                              \
                                                                                                 \
  template <>                                                                                    \
  CUVS_EXPORT cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT> distribute<T, IdxT>(  \
    const raft::resources& res, const std::string& filename)                                     \
  {                                                                                              \
    auto idx = cuvs::neighbors::mg_index<ivf_flat::index<T, IdxT>, T, IdxT>(res, REPLICATED);    \
    cuvs::neighbors::snmg::detail::deserialize_and_distribute(res, idx, filename);               \
    return idx;                                                                                  \
  }                                                                                              \
  } /* namespace cuvs::neighbors::ivf_flat */

CUVS_INST_MG_FLAT(float, int64_t);
CUVS_INST_MG_FLAT(half, int64_t);
CUVS_INST_MG_FLAT(int8_t, int64_t);
CUVS_INST_MG_FLAT(uint8_t, int64_t);

#undef CUVS_INST_MG_FLAT

#define CUVS_INST_MG_PQ(T, IdxT)                                                            \
  namespace cuvs::neighbors::ivf_pq {                                                       \
  using namespace cuvs::neighbors;                                                          \
                                                                                            \
  cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT> build(                            \
    const raft::resources& res,                                                             \
    const mg_index_params<ivf_pq::index_params>& index_params,                              \
    raft::host_matrix_view<const T, int64_t, row_major> index_dataset)                      \
  {                                                                                         \
    cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT> index(res, index_params.mode);  \
    cuvs::neighbors::snmg::detail::build(                                                   \
      res,                                                                                  \
      index,                                                                                \
      static_cast<const cuvs::neighbors::index_params*>(&index_params),                     \
      index_dataset);                                                                       \
    return index;                                                                           \
  }                                                                                         \
                                                                                            \
  void extend(const raft::resources& res,                                                   \
              cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT>& index,               \
              raft::host_matrix_view<const T, int64_t, row_major> new_vectors,              \
              std::optional<raft::host_vector_view<const IdxT, int64_t>> new_indices)       \
  {                                                                                         \
    cuvs::neighbors::snmg::detail::extend(res, index, new_vectors, new_indices);            \
  }                                                                                         \
                                                                                            \
  void search(const raft::resources& res,                                                   \
              const cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT>& index,         \
              const mg_search_params<ivf_pq::search_params>& search_params,                 \
              raft::host_matrix_view<const T, int64_t, row_major> queries,                  \
              raft::host_matrix_view<IdxT, int64_t, row_major> neighbors,                   \
              raft::host_matrix_view<float, int64_t, row_major> distances)                  \
  {                                                                                         \
    cuvs::neighbors::snmg::detail::search(                                                  \
      res,                                                                                  \
      index,                                                                                \
      static_cast<const cuvs::neighbors::search_params*>(&search_params),                   \
      queries,                                                                              \
      neighbors,                                                                            \
      distances);                                                                           \
  }                                                                                         \
                                                                                            \
  void serialize(const raft::resources& res,                                                \
                 const cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT>& index,      \
                 const std::string& filename)                                               \
  {                                                                                         \
    cuvs::neighbors::snmg::detail::serialize(res, index, filename);                         \
  }                                                                                         \
                                                                                            \
  template <>                                                                               \
  CUVS_EXPORT cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT> deserialize<T, IdxT>( \
    const raft::resources& res, const std::string& filename)                                \
  {                                                                                         \
    auto idx = cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT>(res, filename);      \
    return idx;                                                                             \
  }                                                                                         \
                                                                                            \
  template <>                                                                               \
  CUVS_EXPORT cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT> distribute<T, IdxT>(  \
    const raft::resources& res, const std::string& filename)                                \
  {                                                                                         \
    auto idx = cuvs::neighbors::mg_index<ivf_pq::index<IdxT>, T, IdxT>(res, REPLICATED);    \
    cuvs::neighbors::snmg::detail::deserialize_and_distribute(res, idx, filename);          \
    return idx;                                                                             \
  }                                                                                         \
  } /* namespace cuvs::neighbors::ivf_pq */

CUVS_INST_MG_PQ(float, int64_t);
CUVS_INST_MG_PQ(half, int64_t);
CUVS_INST_MG_PQ(int8_t, int64_t);
CUVS_INST_MG_PQ(uint8_t, int64_t);

#undef CUVS_INST_MG_PQ
