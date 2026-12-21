/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ann_hnsw_ace.cuh"

#include <hnswlib/hnswlib.h>

#include <filesystem>
#include <ios>
#include <string>
#include <vector>

#include <unistd.h>

namespace cuvs::neighbors::hnsw {

TEST(CagraAceWorkspace, FailurePreservesCallerDirectory)
{
  test_ace_workspace_failure_preserves_caller_directory<float>();
}

TEST(CagraAceWorkspace, FailureDoesNotTruncateExistingArtifact)
{
  test_ace_workspace_failure_does_not_truncate_existing_artifact<float>();
}

TEST(FileIo, ExclusiveNumpyCreateFailureRemovesPartialFile)
{
  test_exclusive_numpy_create_failure_removes_partial_file();
}

TEST(HnswAceWorkspace, ExistingIndexIsNotTruncated)
{
  test_hnsw_ace_build_does_not_truncate_existing_index<float>();
}

TEST(HnswAceWorkspace, SavesExtendedDiskIndex)
{
  raft::resources res;
  test_detail::ace_workspace_directory workspace;
  auto dataset = test_detail::make_workspace_test_dataset<float>();
  for (size_t i = 0; i < dataset.size(); ++i) {
    dataset.data_handle()[i] = static_cast<float>(i % 251);
  }
  index_params params;
  params.M = 8;
  graph_build_params::ace_params ace;
  ace.use_disk              = true;
  ace.build_dir             = workspace.path().string();
  params.graph_build_params = ace;
  auto index                = hnsw::build(res, params, raft::make_const_mdspan(dataset.view()));
  const auto original       = index->file_path();
  ASSERT_FALSE(original.empty());
  const auto saved = (workspace.path() / "extended.bin").string();

  auto added = raft::make_host_matrix<float, int64_t>(1, dataset.extent(1));
  std::fill_n(added.data_handle(), added.size(), -1.0f);
  auto empty =
    raft::make_host_matrix_view<const float, int64_t>(added.data_handle(), 0, dataset.extent(1));
  hnsw::extend(res, extend_params{1}, empty, *index);
  hnsw::serialize(res, saved, *index);
  EXPECT_EQ(index->get_index(), nullptr);
  EXPECT_EQ(std::filesystem::file_size(saved), std::filesystem::file_size(original));

  hnsw::extend(res, extend_params{1}, raft::make_const_mdspan(added.view()), *index);
  EXPECT_EQ(index->file_path(), original);

  const auto missing = workspace.path() / "missing" / "index.bin";
  EXPECT_THROW(hnsw::serialize(res, missing.string(), *index), raft::logic_error);
  EXPECT_THROW(hnsw::serialize(res, "/dev/null", *index), raft::logic_error);

  const auto hard_link = workspace.path() / "hard-link.bin";
  const auto symlink   = workspace.path() / "symlink.bin";
  std::filesystem::create_hard_link(original, hard_link);
  std::filesystem::create_symlink(original, symlink);
  EXPECT_THROW(hnsw::serialize(res, original, *index), raft::logic_error);
  EXPECT_THROW(hnsw::serialize(res, hard_link.string(), *index), raft::logic_error);
  EXPECT_THROW(hnsw::serialize(res, symlink.string(), *index), raft::logic_error);

  // A replacement at the recorded path and the original inode are both protected.
  const auto successor = workspace.path() / "successor.bin";
  std::filesystem::copy_file(original, successor);
  std::filesystem::rename(successor, original);
  ASSERT_FALSE(std::filesystem::equivalent(original, hard_link));
  EXPECT_THROW(hnsw::serialize(res, original, *index), raft::logic_error);
  EXPECT_THROW(hnsw::serialize(res, symlink.string(), *index), raft::logic_error);
  EXPECT_THROW(hnsw::serialize(res, hard_link.string(), *index), raft::logic_error);

  // Saving a fresh index must not require room for a suffix on the requested filename.
  const auto name_max = ::pathconf(workspace.path().c_str(), _PC_NAME_MAX);
  ASSERT_GT(name_max, 0);
  const auto fresh = workspace.path() / std::string(name_max, 'x');
  hnsw::serialize(res, fresh.string(), *index);
  using perms = std::filesystem::perms;
  EXPECT_EQ(std::filesystem::status(fresh).permissions() & (perms::group_all | perms::others_all),
            perms::none);
  // Overwriting an existing file must update the original inode.
  const auto saved_link = workspace.path() / "saved-link.bin";
  std::filesystem::create_hard_link(saved, saved_link);
  hnsw::serialize(res, saved, *index);
  EXPECT_TRUE(std::filesystem::equivalent(saved, saved_link));
  EXPECT_EQ(std::filesystem::file_size(fresh), std::filesystem::file_size(saved));
  hnswlib::L2Space<float, float> space(dataset.extent(1));
  hnswlib::HierarchicalNSW<float> reloaded(&space, saved);
  ASSERT_EQ(reloaded.getCurrentElementCount(), dataset.extent(0) + 1);
  EXPECT_EQ(reloaded.getDataByLabel<float>(dataset.extent(0)),
            std::vector<float>(dataset.extent(1), -1.0f));
#ifdef __linux__
  // Exercise the patched writer directly since disk-backed saves reject devices before writing.
  EXPECT_THROW(reloaded.saveIndex("/dev/full"), std::ios_base::failure);
#endif
  hnswlib::HierarchicalNSW<float> unchanged(&space, original);
  EXPECT_EQ(unchanged.getCurrentElementCount(), dataset.extent(0));
}

typedef AnnHnswAceTest<float, float, uint32_t> AnnHnswAceTest_float;
TEST_P(AnnHnswAceTest_float, AnnHnswAceBuild) { this->testHnswAceBuild(); }

INSTANTIATE_TEST_CASE_P(AnnHnswAceTest, AnnHnswAceTest_float, ::testing::ValuesIn(hnsw_ace_inputs));

typedef AnnHnswAceTest<float, float, uint32_t> AnnHnswAceInvalidPartitionTest_float;
TEST_P(AnnHnswAceInvalidPartitionTest_float, RejectsTooManyPartitions)
{
  this->testHnswAceRejectsTooManyPartitions();
}

INSTANTIATE_TEST_CASE_P(AnnHnswAceInvalidPartitionTest,
                        AnnHnswAceInvalidPartitionTest_float,
                        ::testing::ValuesIn(hnsw_ace_invalid_partition_inputs));

// Test for memory limit fallback to disk mode
typedef AnnHnswAceTest<float, float, uint32_t> AnnHnswAceMemoryFallbackTest_float;
TEST_P(AnnHnswAceMemoryFallbackTest_float, AnnHnswAceMemoryLimitFallback)
{
  this->testHnswAceMemoryLimitFallback();
}

INSTANTIATE_TEST_CASE_P(AnnHnswAceMemoryFallbackTest,
                        AnnHnswAceMemoryFallbackTest_float,
                        ::testing::ValuesIn(hnsw_ace_memory_fallback_inputs));

typedef AnnHnswAceTest<float, float, uint32_t> AnnHnswAceLayeredTest_float;
TEST_P(AnnHnswAceLayeredTest_float, AnnHnswAceLayeredBuildDeserializeSearch)
{
  this->testHnswAceLayeredBuildDeserializeSearch();
}

INSTANTIATE_TEST_CASE_P(AnnHnswAceLayeredTest,
                        AnnHnswAceLayeredTest_float,
                        ::testing::ValuesIn(hnsw_ace_layered_inputs));

// Test for in-memory CAGRA -> HNSW disk-spill conversion
typedef AnnHnswAceTest<float, float, uint32_t> AnnHnswInmemSpillTest_float;
TEST_P(AnnHnswInmemSpillTest_float, AnnHnswFromCagraInmemSpill)
{
  this->testHnswFromCagraInmemSpill();
}

INSTANTIATE_TEST_CASE_P(AnnHnswInmemSpillTest,
                        AnnHnswInmemSpillTest_float,
                        ::testing::ValuesIn(hnsw_inmem_spill_inputs));

}  // namespace cuvs::neighbors::hnsw
