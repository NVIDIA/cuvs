// Experiment harness, tests of the whole pipeline: Build, library against batched error and recall, rebalancing, convergence.
// Not part of the library. Included by pq_exp_main.cu.
#pragma once

#include <gtest/gtest.h>

#include "pq_exp_ivf_pq_build.cuh"  // build_batched, timers, compare helpers
#include "pq_exp_new.cuh"           // new batched versions
#include "pq_exp_old.cuh"           // old / reference versions
#include "pq_exp_rebalancing.cuh"   // load_eval_data, run_one
#include "pq_exp_util.cuh"          // env_int, file reading, timing statistics, recall

#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/host_mdarray.hpp>
#include <raft/core/resources.hpp>
#include <raft/random/rng.cuh>
#include <raft/util/cudart_utils.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

namespace pqd = cuvs::neighbors::ivf_pq::detail;
using namespace pq_exp;

namespace {

// Builds an index on a toy dataset several times and reports timing statistics.
void run_build(pqd::pq_exp_variant variant, const char* variant_name, int n_warmup, int n_repeats)
{
  raft::resources handle;

  // The dataset in HOST memory, as a user of the library hands it over (build copies only the trainset
  // to the GPU and streams the rest in batches when it encodes the vectors): the rows of a .fbin file
  // (PQ_EXP_DATA; all rows unless PQ_EXP_N_ROWS limits them) or random floats (a toy, 100000 rows).
  const char* data_path = std::getenv("PQ_EXP_DATA");
  const bool real_data  = data_path != nullptr && *data_path != '\0';
  int64_t n_rows        = env_int("PQ_EXP_N_ROWS", real_data ? 0 : 100000);
  if (real_data && n_rows == 0) { n_rows = fbin_rows(data_path); }
  int64_t dim  = real_data ? fbin_dim(data_path) : env_int("PQ_EXP_DIM", 128);
  auto dataset = raft::make_host_matrix<float, int64_t>(n_rows, dim);
  if (real_data) {
    fbin_read(data_path, n_rows, dim, dataset.data_handle());
  } else {
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (int64_t i = 0; i < n_rows * dim; i++) {
      dataset.data_handle()[i] = normal(rng);
    }
  }

  // params
  cuvs::neighbors::ivf_pq::index_params params;
  params.n_lists           = env_int("PQ_EXP_N_LISTS", 1024);  // the library's default
  params.pq_dim            = env_int("PQ_EXP_PQ_DIM", 32);
  params.pq_bits           = env_int("PQ_EXP_PQ_BITS", 8);
  params.kmeans_n_iters    = env_int("PQ_EXP_KMEANS_ITERS", 20);
  params.codebook_kind     = cuvs::neighbors::ivf_pq::codebook_gen::PER_SUBSPACE;
  params.metric            = cuvs::distance::DistanceType::L2Expanded;
  params.add_data_on_build = false;  // we only care about training the codebooks
  // The fraction of the data used for training (the benchmark configurations say ratio 10 = 0.1).
  if (const char* fraction = std::getenv("PQ_EXP_TRAINSET_FRACTION")) {
    params.kmeans_trainset_fraction = std::atof(fraction);
  }

  cudaStream_t stream = raft::resource::get_cuda_stream(handle).get();

  std::vector<float> train_times, build_times;
  for (int i = 0; i < n_warmup + n_repeats; i++) {
    float train_ms = 0;
    pqd::pq_exp_options opts;
    opts.variant  = variant;
    opts.train_ms = &train_ms;  // build_batched stores the PQ-training time here

    pqd::gpu_timer timer;
    timer.start(stream);
    auto idx = pqd::build_batched<float, int64_t>(
      handle, params, raft::make_const_mdspan(dataset.view()), opts);
    float build_ms = timer.stop(stream);

    bool is_warmup = i < n_warmup;
    std::printf("[train] %s run %d%s: %.1f ms   [build] %.1f ms\n",
                variant_name,
                i,
                is_warmup ? " (warmup)" : "",
                train_ms,
                build_ms);
    if (!is_warmup) {
      train_times.push_back(train_ms);
      build_times.push_back(build_ms);
    }
  }

  print_stats("train", variant_name, compute_stats(train_times), n_repeats, n_warmup);
  print_stats("build", variant_name, compute_stats(build_times), n_repeats, n_warmup);
}

}  // namespace

// THE REBALANCING TEST: for every dataset, for 25, 50 and 100 k-means iterations and every setting,
// build the index with the library's rebalancing ("old") and without it ("new"), search it, and print
// one row per setting: the reconstruction error, recall (top 10) and the 1%-recall (rank by rank, with exact
// distances) of both, and their ratios new / old.
// There are no flags: edit the lists below.
TEST(PqExperiment, Rebalancing)
{
  const char* datasets[] = {"/data_1/data/deep_1M/base.1M.fbin",
                            "/data_1/data/sift-128-euclidean/base.fbin",
                            "/data_2/data/openai_5M_newsplit/base.5M.fbin",
                            "/data_1/data/wiki_all_1M/base.1M.fbin"};
  struct setting {
    int pq_len;  // numbers per piece: pq_dim = dim / pq_len
    uint32_t pq_bits;
  };
  const setting settings[]       = {{8, 4}, {8, 8}, {4, 8}, {2, 8}, {1, 8}};  // pq_dim from small to large
  const uint32_t iters_list[]    = {25, 50, 100};

  raft::resources handle;
  for (const char* path : datasets) {
    const eval_data data   = load_eval_data(path);
    const std::string name = std::filesystem::path(path).parent_path().filename().string();

    for (const uint32_t iters : iters_list) {
      std::printf("\n%s, %u k-means iterations, %ld base vectors of norm 0 (left out of err).\n"
                  "old = the library's rebalancing, new = no rebalancing, ratio = new / old.\n"
                  "  err   mean relative reconstruction error of the indexed vectors, decoded from the index: the squared distance to the\n"
                  "        reconstruction divided by the squared norm of the vector (worse if the ratio > 1)\n"
                  "  rec   recall (top 10) with %u probes (worse if the ratio < 1)\n"
                  "  1%%    share of the returned neighbors whose exact distance is within 1%% of the true distance at the\n"
                  "        same rank (i-th closest returned vs i-th nearest neighbor) (worse if the ratio < 1)\n\n",
                  name.c_str(), iters, (long)data.n_zero_norm, kNumProbes);
      std::printf("%-18s %4s %6s %6s %4s  %9s %9s %7s  %7s %7s %7s  %7s %7s %7s\n",
                  "dataset", "dim", "pq_dim", "pq_len", "bits",
                  "err old", "err new", "ratio", "rec old", "rec new", "ratio", "1% old", "1% new", "ratio");
      std::printf("%s\n", std::string(124, '-').c_str());
      for (const setting& s : settings) {
        const measurement old_m = run_one(handle, data, s.pq_len, s.pq_bits, true, iters);
        const measurement new_m = run_one(handle, data, s.pq_len, s.pq_bits, false, iters);
        std::printf("%-18s %4ld %6u %6d %4u  %9.4g %9.4g %7.3f  %7.4f %7.4f %7.3f  %7.4f %7.4f %7.3f\n",
                    name.c_str(),
                    (long)data.dim,
                    uint32_t(data.dim / s.pq_len),
                    s.pq_len,
                    s.pq_bits,
                    old_m.error,
                    new_m.error,
                    new_m.error / old_m.error,
                    old_m.recall,
                    new_m.recall,
                    new_m.recall / old_m.recall,
                    old_m.eps_recall,
                    new_m.eps_recall,
                    new_m.eps_recall / old_m.eps_recall);
      }
    }
  }
}

// THE CONVERGENCE TEST: does the error keep falling with many more k-means iterations, and does the
// balanced k-means (the library's rebalancing, "old") settle somewhere? For deep and sift with 8-bit
// codebooks and pq_len 4, 2 and 1, the error and the recall (top 10) after 25 ... 400 iterations, with
// the library's rebalancing ("old") and without it ("new"). Each row is an independent build.
// There are no flags: edit the lists below.
TEST(PqExperiment, Convergence)
{
  const char* datasets[]        = {"/data_1/data/deep_1M/base.1M.fbin", "/data_1/data/sift-128-euclidean/base.fbin"};
  const int pq_lens[]           = {4, 2, 1};
  const uint32_t iters_list[]   = {25, 50, 100, 200, 400};
  const uint32_t pq_bits        = 8;

  raft::resources handle;
  for (const char* path : datasets) {
    const eval_data data   = load_eval_data(path);
    const std::string name = std::filesystem::path(path).parent_path().filename().string();

    std::printf("\n%s. old = the library's rebalancing, new = no rebalancing, ratio = new / old.\n"
                "  err   mean relative reconstruction error of the indexed vectors (worse if the ratio > 1)\n"
                "  rec   recall (top 10) with %u probes (worse if the ratio < 1)\n\n",
                name.c_str(), kNumProbes);
    std::printf("%-18s %6s %5s  %9s %9s %7s  %7s %7s %7s\n",
                "dataset", "pq_len", "iters", "err old", "err new", "ratio", "rec old", "rec new", "ratio");
    std::printf("%s\n", std::string(88, '-').c_str());
    for (const int pq_len : pq_lens) {
      for (const uint32_t iters : iters_list) {
        const measurement old_m = run_one(handle, data, pq_len, pq_bits, true, iters);
        const measurement new_m = run_one(handle, data, pq_len, pq_bits, false, iters);
        std::printf("%-18s %6d %5u  %9.4g %9.4g %7.3f  %7.4f %7.4f %7.3f\n",
                    name.c_str(),
                    pq_len,
                    iters,
                    old_m.error,
                    new_m.error,
                    new_m.error / old_m.error,
                    old_m.recall,
                    new_m.recall,
                    new_m.recall / old_m.recall);
      }
    }
  }
}

// THE BATCHED PIPELINE TEST: does the batched training (the batched EM loop, PER_SUBSPACE codebooks)
// give the same quality as the library's looped training? Same data, 25 k-means iterations, the
// library's rebalancing in both. The labels differ slightly (TF32 in the batched predict), so the
// centers are not compared, only the error and the recall. The EM iterations are also compared: the
// library's loop runs a different number of iterations per subspace (min - max), the batched loop
// runs until the largest limit, so its number should be about the library's max.
// There are no flags: edit the lists below.
TEST(PqExperiment, BatchedPipeline)
{
  using cuvs::neighbors::ivf_pq::detail::pq_exp_variant;
  const char* datasets[] = {"/data_1/data/deep_1M/base.1M.fbin",
                            "/data_1/data/sift-128-euclidean/base.fbin",
                            "/data_2/data/openai_5M_newsplit/base.5M.fbin",
                            "/data_1/data/wiki_all_1M/base.1M.fbin"};
  const int pq_lens[]      = {8, 4, 2};
  const uint32_t pq_bits   = 8;
  const uint32_t n_iters   = 25;

  raft::resources handle;
  std::printf("\nlib = the library's looped training, bat = the batched training, ratio = bat / lib.\n"
              "  err   mean relative reconstruction error (worse if the ratio > 1)\n"
              "  rec   recall (top 10) with %u probes (worse if the ratio < 1)\n"
              "  iters EM iterations: lib = min-max over the subspaces, bat = the loop's count\n\n",
              kNumProbes);
  std::printf("%-18s %4s %6s  %9s %9s %7s  %7s %7s %7s  %9s %5s\n",
              "dataset", "dim", "pq_len", "err lib", "err bat", "ratio", "rec lib", "rec bat", "ratio",
              "iters lib", "bat");
  std::printf("%s\n", std::string(110, '-').c_str());
  for (const char* path : datasets) {
    const eval_data data   = load_eval_data(path);
    const std::string name = std::filesystem::path(path).parent_path().filename().string();
    for (const int pq_len : pq_lens) {
      pqd::em_iteration_counts.clear();
      const measurement lib = run_one(handle, data, pq_len, pq_bits, true, n_iters, pq_exp_variant::old_loop);
      const auto lib_counts = pqd::em_iteration_counts;
      pqd::em_iteration_counts.clear();
      const measurement bat = run_one(handle, data, pq_len, pq_bits, true, n_iters, pq_exp_variant::batched_3d);
      const auto bat_counts = pqd::em_iteration_counts;

      const auto lib_range = std::minmax_element(lib_counts.begin(), lib_counts.end());
      char lib_iters[32];
      std::snprintf(lib_iters, sizeof(lib_iters), "%u-%u", *lib_range.first, *lib_range.second);
      std::printf("%-18s %4ld %6d  %9.4g %9.4g %7.3f  %7.4f %7.4f %7.3f  %9s %5u\n",
                  name.c_str(),
                  (long)data.dim,
                  pq_len,
                  lib.error,
                  bat.error,
                  bat.error / lib.error,
                  lib.recall,
                  bat.recall,
                  bat.recall / lib.recall,
                  lib_iters,
                  bat_counts.empty() ? 0u : bat_counts.back());
    }
  }
}

// THE BATCHED PIPELINE STATISTICS: is the batched training different from the library's looped training
// by more than the noise of a training run? Like RebalancingVariance, but the two modes compared are the
// library's looped training ("lib") and the batched training ("bat"), both with the library's
// rebalancing. For every dataset and pq_len, the dataset is trained on in its original order and in
// n_permutations - 1 random orders; the same order is used for both modes, so for every permutation the
// difference is taken: how much worse "bat" is (a positive diff means that bat is worse). The table
// shows the mean and std of each mode, the mean and std of the diff, the 95% confidence interval of the
// mean diff, and whether it excludes 0.
// There are no flags: edit the lists below. n_permutations must be 5, 10, 20 or 30 (see t_value).
TEST(PqExperiment, BatchedPipelineStats)
{
  using cuvs::neighbors::ivf_pq::detail::pq_exp_variant;
  struct dataset_setting {
    const char* path;
    int n_permutations;  // openai is large (every permutation is a copy of 30 GB), so fewer
  };
  const dataset_setting datasets[] = {{"/data_1/data/deep_1M/base.1M.fbin", 10},
                                      {"/data_1/data/sift-128-euclidean/base.fbin", 10},
                                      {"/data_1/data/wiki_all_1M/base.1M.fbin", 10},
                                      {"/data_2/data/openai_5M_newsplit/base.5M.fbin", 5}};
  const int pq_lens[]    = {8, 4, 2};
  const uint32_t pq_bits = 8;
  const uint32_t n_iters = 25;

  raft::resources handle;
  for (const dataset_setting& ds : datasets) {
    const int n_permutations = ds.n_permutations;
    const eval_data original = load_eval_data(ds.path);
    const std::string name   = std::filesystem::path(ds.path).parent_path().filename().string();

    // error[pq_len index][mode][permutation] and recall[...] (recall in percent); mode 0 = lib, 1 = bat
    std::vector<std::vector<std::vector<double>>> error(std::size(pq_lens), std::vector<std::vector<double>>(2));
    auto recall = error;  // the same shape
    for (int p = 0; p < n_permutations; p++) {
      eval_data permuted;
      if (p > 0) { permuted = permuted_copy(original, uint32_t(p)); }
      const eval_data& data = (p == 0) ? original : permuted;
      for (size_t s = 0; s < std::size(pq_lens); s++) {
        for (int mode = 0; mode < 2; mode++) {
          const measurement m = run_one(handle,
                                        data,
                                        pq_lens[s],
                                        pq_bits,
                                        true,
                                        n_iters,
                                        mode == 0 ? pq_exp_variant::old_loop : pq_exp_variant::batched_3d);
          error[s][mode].push_back(m.error);
          recall[s][mode].push_back(100 * m.recall);
        }
      }
      std::printf("[stats] %s | permutation %d/%d done\n", name.c_str(), p + 1, n_permutations);
    }

    std::printf("\n%s: %d permutations of the rows, %u k-means iterations, 8-bit codebooks.\n"
                "  lib / bat   mean and std over the permutations, library's looped training / batched training\n"
                "  diff        how much worse bat is, for every permutation: its mean and std, and the 95%% "
                "confidence interval of the mean\n"
                "  change %%    diff as a percentage of the lib mean\n"
                "  different   does the 95%% interval exclude 0?\n\n",
                name.c_str(), n_permutations, n_iters);
    // Prints one table: values[pq_len index][mode][permutation]. `lower_is_better`: true for the error,
    // false for the recall. The diff is always how much worse bat is.
    auto print_table = [&](const std::string& heading,
                           const std::vector<std::vector<std::vector<double>>>& values,
                           bool lower_is_better) {
      std::printf("%s\n", heading.c_str());
      std::printf("%-18s %6s  %11s %9s  %11s %9s  %11s %9s  %-24s  %9s  %s\n",
                  "dataset", "pq_len", "lib mean", "lib std", "bat mean", "bat std", "diff mean", "diff std",
                  "95% interval of diff", "change %", "different");
      std::printf("%s\n", std::string(140, '-').c_str());
      for (size_t s = 0; s < std::size(pq_lens); s++) {
        const auto& lib = values[s][0];
        const auto& bat = values[s][1];
        std::vector<double> diff(n_permutations);
        for (int p = 0; p < n_permutations; p++) {
          diff[p] = lower_is_better ? bat[p] - lib[p] : lib[p] - bat[p];
        }
        const mean_and_std l = compute_mean_and_std(lib);
        const mean_and_std b = compute_mean_and_std(bat);
        const mean_and_std d = compute_mean_and_std(diff);
        const double half_width = t_value(n_permutations, 95) * d.stdev / std::sqrt(double(n_permutations));
        char interval[64];
        std::snprintf(interval, sizeof(interval), "[%.4g, %.4g]", d.mean - half_width, d.mean + half_width);
        std::printf("%-18s %6d  %11.5g %9.3g  %11.5g %9.3g  %11.5g %9.3g  %-24s  %9.3g  %s\n",
                    name.c_str(),
                    pq_lens[s],
                    l.mean,
                    l.stdev,
                    b.mean,
                    b.stdev,
                    d.mean,
                    d.stdev,
                    interval,
                    100 * d.mean / l.mean,
                    std::abs(d.mean) > half_width ? "yes" : "no");
      }
    };
    print_table("Relative reconstruction error:", error, true);
    print_table("\nRecall (top 10, in percent), " + std::to_string(kNumProbes) + " probes:", recall, false);
  }
}

// THE VARIANCE TEST: how much does the reconstruction error change just because of the ORDER of the
// vectors? The dataset is trained on (all the points are used for the training) in its original order
// and in n_permutations - 1 random orders (fixed seeds), with the library's rebalancing and without it.
// The same order is used for both modes, so for every permutation the difference (without) - (with) is
// taken. The table shows, for every setting, the mean and the std of the error of each mode over the
// permutations, the mean and the std of the difference, its confidence interval, and whether the
// interval excludes 0 (that is, whether the two modes differ by more than the noise of a training run).
// There are no flags: edit the values below.
TEST(PqExperiment, RebalancingVariance)
{
  const char* path = "/data_1/data/deep_1M/base.1M.fbin";
  struct setting {
    int pq_len;  // numbers per piece: pq_dim = dim / pq_len
    uint32_t pq_bits;
  };
  const setting settings[]       = {{8, 4}, {8, 8}, {4, 8}, {2, 8}, {1, 8}};  // pq_dim from small to large
  const int n_permutations       = 10;   // permutation 0 is the original order (5, 10, 20 or 30: see t_value)
  const uint32_t iteration_counts[] = {25, 50, 100, 200, 400};  // k-means iterations: one pair of tables for each
  const double trainset_fraction = 1.0;  // all the points are used for the training

  raft::resources handle;
  const eval_data original = load_eval_data(path);
  const std::string name   = std::filesystem::path(path).parent_path().filename().string();

  for (const uint32_t iters : iteration_counts) {
  // error[setting][mode][permutation] and recall[setting][mode][permutation] (recall in percent);
  // mode 0 = with the library's rebalancing, 1 = without it
  std::vector<std::vector<std::vector<double>>> error(std::size(settings),
                                                      std::vector<std::vector<double>>(2));
  auto recall = error;  // the same shape
  for (int p = 0; p < n_permutations; p++) {
    eval_data permuted;
    if (p > 0) { permuted = permuted_copy(original, uint32_t(p)); }
    const eval_data& data = (p == 0) ? original : permuted;
    for (size_t s = 0; s < std::size(settings); s++) {
      for (int mode = 0; mode < 2; mode++) {
        auto idx = build_index(
          handle, data, settings[s].pq_len, settings[s].pq_bits, mode == 0, iters, trainset_fraction);
        error[s][mode].push_back(compute_error(handle, idx, data));
        const auto returned_ids = search_index(handle, idx, data);
        recall[s][mode].push_back(
          100 * compute_recall(returned_ids, data.true_ids, data.n_queries, kNumNeighbors, data.true_ids_per_query));
      }
    }
    std::printf("[variance] %u iterations | permutation %d/%d done\n", iters, p + 1, n_permutations);
  }

  std::printf("\n%s: %d permutations of the rows, %u k-means iterations, all the points used for the "
              "training.\n"
              "  with / without   mean and std over the permutations, with the library's rebalancing / "
              "without it\n"
              "  diff             how much worse 'without' is, for every permutation: its mean and std, and "
              "the 95%% confidence interval of the mean\n"
              "  change %%         diff as a percentage of the 'with' mean\n"
              "  different at     does the interval exclude 0 at 90%% / 95%% / 99%% confidence?\n\n",
              name.c_str(), n_permutations, iters);
  // Prints one table: values[setting][mode][permutation], mode 0 = with rebalancing, 1 = without it.
  // `lower_is_better`: true for the error, false for the recall. The "diff" of the table is always how
  // much worse "without" is, so a positive diff means that the rebalancing helps.
  auto print_table = [&](const std::string& heading,
                         const std::vector<std::vector<std::vector<double>>>& values,
                         bool lower_is_better) {
  std::printf("%s\n", heading.c_str());
  std::printf("%-18s %6s %4s  %11s %9s  %11s %9s  %11s %9s  %-24s  %9s  %-24s  %s\n",
              "dataset", "pq_len", "bits", "with mean", "with std", "without", "w/o std", "diff mean",
              "diff std", "95% interval of diff", "change %", "95% interval of change %",
              "different at 90 / 95 / 99");
  std::printf("%s\n", std::string(190, '-').c_str());
  for (size_t s = 0; s < std::size(settings); s++) {
    const auto& with    = values[s][0];
    const auto& without = values[s][1];
    std::vector<double> diff(n_permutations);
    for (int p = 0; p < n_permutations; p++) {
      diff[p] = lower_is_better ? without[p] - with[p] : with[p] - without[p];
    }
    const mean_and_std w = compute_mean_and_std(with);
    const mean_and_std o = compute_mean_and_std(without);
    const mean_and_std d = compute_mean_and_std(diff);
    auto half_width      = [&](int confidence) {
      return t_value(n_permutations, confidence) * d.stdev / std::sqrt(double(n_permutations));
    };
    auto different = [&](int confidence) { return std::abs(d.mean) > half_width(confidence) ? "yes" : "no"; };
    char interval[64];
    std::snprintf(interval, sizeof(interval), "[%.4g, %.4g]", d.mean - half_width(95), d.mean + half_width(95));
    char change_interval[64];  // the same interval as a percentage of the "with" mean
    std::snprintf(change_interval, sizeof(change_interval), "[%.3g, %.3g]",
                  100 * (d.mean - half_width(95)) / w.mean, 100 * (d.mean + half_width(95)) / w.mean);
    std::printf("%-18s %6d %4u  %11.5g %9.3g  %11.5g %9.3g  %11.5g %9.3g  %-24s  %9.3g  %-24s  %s / %s / %s\n",
                name.c_str(),
                settings[s].pq_len,
                settings[s].pq_bits,
                w.mean,
                w.stdev,
                o.mean,
                o.stdev,
                d.mean,
                d.stdev,
                interval,
                100 * d.mean / w.mean,
                change_interval,
                different(90),
                different(95),
                different(99));
  }
  };

  print_table("Relative reconstruction error:", error, true);
  print_table("\nRecall (top 10, in percent), " + std::to_string(kNumProbes) + " probes:", recall, false);
  }
}

// THE CONVERGENCE CURVE: the k-means cost of the PQ training (the sum over the subspaces of the squared
// distance of the training vectors to their centers), recorded every kCostEvery iterations, with the
// library's rebalancing and without it. One build per setting and mode, in the original order of the
// vectors, with all the points used for the training. Every point of a curve is printed as one line
// `[curve] pq_len,pq_bits,mode,iteration,cost`, for the plotting script. The iteration is the loop's own
// counter, so with the rebalancing the curve can run past the 400 iterations asked for.
TEST(PqExperiment, ConvergenceCurve)
{
  const char* path = "/data_1/data/deep_1M/base.1M.fbin";
  struct setting {
    int pq_len;
    uint32_t pq_bits;
  };
  const setting settings[]       = {{8, 8}, {4, 8}, {2, 8}, {1, 8}};
  const uint32_t iters           = 400;
  const double trainset_fraction = 1.0;  // all the points are used for the training

  raft::resources handle;
  const eval_data data = load_eval_data(path);
  std::printf("[curve] pq_len,pq_bits,mode,iteration,cost\n");
  for (const setting& st : settings) {
    for (int mode = 0; mode < 2; mode++) {  // 0 = with the library's rebalancing, 1 = without it
      std::vector<double> cost_curve;
      build_index(handle, data, st.pq_len, st.pq_bits, mode == 0, iters, trainset_fraction, &cost_curve);
      for (size_t k = 0; k < cost_curve.size(); k++) {
        std::printf("[curve] %d,%u,%s,%zu,%.9g\n",
                    st.pq_len,
                    st.pq_bits,
                    mode == 0 ? "with" : "without",
                    k * pqd::kCostEvery,
                    cost_curve[k]);
      }
    }
  }
}

// Variant is selected with PQ_EXP_VARIANT=old|3d (default: old).
TEST(PqExperiment, Build)
{
  const char* env  = std::getenv("PQ_EXP_VARIANT");
  std::string name = (env != nullptr && *env != '\0') ? env : "old";
  pqd::pq_exp_variant variant;
  if (name == "old") {
    variant = pqd::pq_exp_variant::old_loop;
  } else if (name == "3d") {
    variant = pqd::pq_exp_variant::batched_3d;
  } else {
    FAIL() << "PQ_EXP_VARIANT must be old or 3d (got '" << name << "')";
  }
  int n_repeats = std::max(1, env_int("PQ_EXP_REPEATS", 5));
  int n_warmup  = std::max(0, env_int("PQ_EXP_WARMUP", 1));
  run_build(variant, name.c_str(), n_warmup, n_repeats);
}
