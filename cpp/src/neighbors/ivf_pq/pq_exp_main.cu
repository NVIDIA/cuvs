// Experiment harness for batching train_per_subset / train_per_cluster.
// Not part of the library: built only as the PQ_EXPERIMENT test target
// (see the PQ_EXPERIMENT block at the end of cpp/tests/CMakeLists.txt).
//
// Run:
//   ./cpp/build/gtests/PQ_EXPERIMENT                         # old looped baseline
//   PQ_EXP_VARIANT=3d ./cpp/build/gtests/PQ_EXPERIMENT       # residuals as [pq_dim, pq_n_rows, pq_len]
//
// Correctness test of the batched calc_centers_and_sizes (random data and labels, no build):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.CalcCentersAndSizes
//
// Environment variables:
//   PQ_EXP_VARIANT=old|3d      which PER_SUBSPACE training to run (default: old)
//   PQ_EXP_REPEATS=N           number of timed runs (default 5)
//   PQ_EXP_WARMUP=N            number of untimed warm-up runs before them (default 1)
//   PQ_EXP_PQ_DIM=N            number of subspaces (default 32); pq_len = ceil(dim / N)
//   PQ_EXP_DIM=N               dimension of the random dataset (default 128)
//   PQ_EXP_N_ROWS=N            number of rows of the random dataset (default 100000)
//   PQ_EXP_PQ_BITS=N           bits per PQ code, so 2^N centers per subspace (default 8)
//   PQ_EXP_KMEANS_ITERS=N      iterations of the k-means of each subspace (default 20)
//   PQ_EXP_N_LISTS=N           number of coarse lists (default 1024, the library's default)
//   PQ_EXP_TRAINSET_FRACTION=F fraction of the rows used for training (default: the library's 0.5)
//   PQ_EXP_PQ_DIM=0            let the library choose pq_dim (dim >= 128: about dim / 2, so pq_len 2)
//   PQ_EXP_RUN_EM=1            run the EM loop of the old k-means (default: off, see pq_exp_old.cuh)
//   PQ_EXP_BALANCE=on|off      rebalancing as the library (on, default), or no adjust_centers at all
//   PQ_EXP_CSV=path            append one result row per run (reconstruction error etc.)
//   PQ_EXP_DATA=path           use the first PQ_EXP_N_ROWS rows of this .fbin file (header: uint32
//                              rows, uint32 dim; then float32 or uint8 row-major, told apart by
//                              the file size; uint8 is converted to float) instead of random data;
//                              by default ALL rows of the file are used (PQ_EXP_N_ROWS limits them);
//                              the dataset is kept in host memory, as the library's build takes it;
//                              PQ_EXP_DIM is then ignored (the dimension comes from the file)
//
// The rebalancing test (settings A-E, with and without rebalancing, error + recall, prints the tables;
// no flags, the datasets and settings are lists inside the test):
//   ./cpp/build/gtests/PQ_EXPERIMENT --gtest_filter=PqExperiment.Rebalancing
//
// Only output lines starting with [train], [build], [summary], [timing], [compare] are ours:
//   ./cpp/build/gtests/PQ_EXPERIMENT | grep -E '^\[(train|build|summary|timing|compare)\]'

#include <gtest/gtest.h>

// The tests, one file per area. Every test is registered with gtest when its file is included, and keeps
// its name (PqExperiment.<name>), so the --gtest_filter values did not change.
#include "pq_exp_test_adjust_centers.cuh"  // AdjustCenters
#include "pq_exp_test_calc_centers.cuh"    // CalcCentersAndSizes, CalcCentersAndSizesPerf
#include "pq_exp_test_pipeline.cuh"        // Build, BatchedPipeline, BatchedPipelineStats, Rebalancing, ...
#include "pq_exp_test_predict.cuh"         // Predict, PredictCutile, PredictBatchedPerf, ...
#include "pq_exp_test_setup.cuh"           // BuildClusters, Residuals, HistogramScratch
