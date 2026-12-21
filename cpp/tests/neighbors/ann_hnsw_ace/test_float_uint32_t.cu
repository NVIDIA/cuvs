/*
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "../ann_hnsw_ace.cuh"

#include "../../../src/neighbors/detail/hnsw_checkpoint.hpp"

#include <hnswlib/hnswlib.h>

#include <csignal>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iterator>
#include <string>
#include <vector>

#include <sys/resource.h>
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

#ifdef __linux__
template <typename Func>
void with_file_size_limit(rlim_t bytes, Func check)
{
  struct rlimit limit{};
  ASSERT_EQ(::getrlimit(RLIMIT_FSIZE, &limit), 0);
  struct sigaction ignore{}, previous{};
  ignore.sa_handler = SIG_IGN;
  ASSERT_EQ(sigemptyset(&ignore.sa_mask), 0);
  ASSERT_EQ(::sigaction(SIGXFSZ, &ignore, &previous), 0);
  struct restore_limits {
    struct rlimit limit;
    struct sigaction action;
    ~restore_limits()
    {
      EXPECT_EQ(::setrlimit(RLIMIT_FSIZE, &limit), 0);
      EXPECT_EQ(::sigaction(SIGXFSZ, &action, nullptr), 0);
    }
  } restore{limit, previous};

  limit.rlim_cur = bytes;
  ASSERT_EQ(::setrlimit(RLIMIT_FSIZE, &limit), 0);
  check();
}

TEST(HnswAceWorkspace, ReservesHolesBeforeOverwritingCheckpoint)
{
  test_detail::ace_workspace_directory workspace;
  const auto saved     = workspace.path() / "sparse.bin";
  const auto alias     = workspace.path() / "alias.bin";
  constexpr off_t size = 256 * 1024;
  {
    std::ofstream out(saved, std::ios::binary);
    out.put('A');
    out.seekp(size - 1);
    out.put('Z');
    out.close();
    ASSERT_TRUE(out);
  }
  std::filesystem::create_hard_link(saved, alias);
  cuvs::util::file_descriptor fd(alias.string(), O_RDWR);
  auto contents = [&] {
    std::ifstream in(saved, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), {});
  };
  const auto before = contents();
  ASSERT_EQ(before.size(), size);

  // The new image fits the logical length. Reserving the interior must still reach
  // the file-size limit, and a failed reservation must preserve both aliases.
  with_file_size_limit(
    size / 2, [&] { EXPECT_EQ(detail::reserve_checkpoint_by_write(fd.get(), size, size), EFBIG); });
  EXPECT_TRUE(std::filesystem::equivalent(saved, alias));
  EXPECT_EQ(contents(), before);
  ASSERT_EQ(detail::reserve_checkpoint_by_write(fd.get(), size, size), 0);
  EXPECT_EQ(contents(), before);
  EXPECT_EQ(::lseek(fd.get(), 0, SEEK_CUR), 0);
}
#endif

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
  hnswlib::L2Space<float, float> space(dataset.extent(1));
#ifdef __linux__
  const auto prior_size    = std::filesystem::file_size(saved);
  const auto extended_size = std::filesystem::file_size(fresh);
  ASSERT_LT(prior_size, extended_size);
  // Reservation must fail before an overwrite through an alias can damage the checkpoint.
  with_file_size_limit(prior_size, [&] {
    try {
      hnsw::serialize(res, saved_link.string(), *index);
      FAIL() << "Expected checkpoint allocation to fail";
    } catch (const raft::logic_error& e) {
      EXPECT_NE(std::string(e.what()).find("Cannot reserve space"), std::string::npos);
    }
  });

  // Keep the last byte buffered until fclose on a fresh output.
  with_file_size_limit(extended_size - 1, [&] {
    const auto partial = workspace.path() / "partial.bin";
    try {
      hnsw::serialize(res, partial.string(), *index);
      FAIL() << "Expected the final HNSW flush to fail";
    } catch (const std::ios_base::failure& e) {
      EXPECT_NE(std::string(e.what()).find("Failed to write HNSW index"), std::string::npos);
    }
    if (std::filesystem::exists(partial)) { EXPECT_EQ(std::filesystem::file_size(partial), 0); }
  });
  EXPECT_TRUE(std::filesystem::equivalent(saved, saved_link));
  EXPECT_EQ(std::filesystem::file_size(saved), prior_size);
  hnswlib::HierarchicalNSW<float> prior(&space, saved);
  EXPECT_EQ(prior.getCurrentElementCount(), dataset.extent(0));
#endif
  hnsw::serialize(res, saved, *index);
  EXPECT_TRUE(std::filesystem::equivalent(saved, saved_link));
  EXPECT_EQ(std::filesystem::file_size(fresh), std::filesystem::file_size(saved));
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
