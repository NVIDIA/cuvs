/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <cuvs/core/dataset/bbq.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/common.hpp>

#include <raft/core/device_mdspan.hpp>
#include <raft/core/error.hpp>
#include <raft/core/operators.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

namespace cuvs::preprocessing::quantize::bbq::detail {

/** The read-only view of a BBQ dataset, as the algorithms take it. */
template <typename DataT>
using bbq_dataset_view_t = cuvs::neighbors::device_bbq_dataset_view<DataT, int64_t>;
/** The read-only encoded rows of a BBQ dataset, as the kernels read them. */
using bbq_encoding_view_t = typename bbq_dataset_view_t<float>::data_view_type;

/**
 * The asymmetric (document, query) layout pairs the distance kernels compute: a packed_1b document
 * against a packed_4b (tensor core), transposed_2b or transposed_4b query, and a transposed_2b
 * document against a transposed_4b query (SIMT).
 */
constexpr auto is_asymmetric_layout_pair(bbq_code_layout document, bbq_code_layout query) noexcept
  -> bool
{
  return (document == bbq_code_layout::packed_1b &&
          (query == bbq_code_layout::packed_4b || query == bbq_code_layout::transposed_2b ||
           query == bbq_code_layout::transposed_4b)) ||
         (document == bbq_code_layout::transposed_2b && query == bbq_code_layout::transposed_4b);
}

/**
 * Checks that @p document and @p query hold the same quantizer up to the layout: the same metric
 * and a bitwise-identical centroid and centroid norm, so that one of them can stand for both
 * sides of a distance.
 */
template <typename DataT>
void check_same_quantizer(raft::resources const& res,
                          const quantizer_view<const DataT>& document,
                          const quantizer_view<const DataT>& query)
{
  RAFT_EXPECTS(document.metric == query.metric,
               "BBQ: the document and query datasets were encoded for different metrics");
  RAFT_EXPECTS(document.dim() == query.dim(),
               "BBQ: the document and query centroids have different dimensions");
}

/**
 * Checks that @p document and @p query are the two sides of an asymmetric distance: the same rows,
 * encoded against the same centroid for the same metric, in a supported pair of layouts.
 */
template <typename DataT>
void check_asymmetric_pair(raft::resources const& res,
                           const bbq_dataset_view_t<DataT>& document,
                           const bbq_dataset_view_t<DataT>& query)
{
  const auto document_quantizer = document.manifest_view();
  const auto query_quantizer    = query.manifest_view();
  RAFT_EXPECTS(is_asymmetric_layout_pair(document_quantizer.layout, query_quantizer.layout),
               "BBQ: (document layout %d, query layout %d) is not a supported asymmetric pair",
               static_cast<int>(document_quantizer.layout),
               static_cast<int>(query_quantizer.layout));
  RAFT_EXPECTS(document.n_rows() == query.n_rows(),
               "BBQ: the document and query datasets do not encode the same rows");
  check_same_quantizer<DataT>(res, document_quantizer, query_quantizer);
}

}  // namespace cuvs::preprocessing::quantize::bbq::detail
