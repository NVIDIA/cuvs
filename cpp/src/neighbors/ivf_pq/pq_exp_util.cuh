// Experiment harness, utilities: a GPU timer, the helpers that compare two device buffers, and the
// helpers of the tests (environment variables, reading .fbin/.ibin files, timing statistics, recall).
// Not part of the library. Included by pq_exp_new.cuh (and so by pq_exp_main.cu).
#pragma once

#include "ivf_pq_build.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace cuvs::neighbors::ivf_pq::detail {

/** cudaEvent timer: start(); ...GPU work...; ms = stop(); (stop() synchronizes the event). */
class gpu_timer {
 public:
  gpu_timer()
  {
    RAFT_CUDA_TRY(cudaEventCreate(&start_));
    RAFT_CUDA_TRY(cudaEventCreate(&stop_));
  }
  ~gpu_timer()
  {
    cudaEventDestroy(start_);
    cudaEventDestroy(stop_);
  }
  gpu_timer(const gpu_timer&)            = delete;
  gpu_timer& operator=(const gpu_timer&) = delete;

  void start(cudaStream_t stream) { RAFT_CUDA_TRY(cudaEventRecord(start_, stream)); }
  float stop(cudaStream_t stream)
  {
    RAFT_CUDA_TRY(cudaEventRecord(stop_, stream));
    RAFT_CUDA_TRY(cudaEventSynchronize(stop_));
    float ms = 0;
    RAFT_CUDA_TRY(cudaEventElapsedTime(&ms, start_, stop_));
    return ms;
  }

 private:
  cudaEvent_t start_{};
  cudaEvent_t stop_{};
};

// ---------------------------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------------------------

struct compare_result {
  double max_abs = 0;  // largest |a - b|
  double max_rel = 0;  // largest |a - b| / max(|b|, tiny)
  size_t n_bad   = 0;  // elements with |a - b| > atol + rtol * |b|
  size_t n       = 0;
};

/** Compares two device buffers of n elements. a = new result, b = reference. */
template <typename T>
inline auto compare_device(raft::resources const& handle,
                           const T* a,
                           const T* b,
                           size_t n,
                           double atol = 1e-5,
                           double rtol = 1e-4) -> compare_result
{
  auto stream = raft::resource::get_cuda_stream(handle);
  std::vector<T> ha(n), hb(n);
  raft::update_host(ha.data(), a, n, stream);
  raft::update_host(hb.data(), b, n, stream);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream.get()));

  compare_result r;
  r.n = n;
  for (size_t i = 0; i < n; i++) {
    double x = static_cast<double>(ha[i]);
    double y = static_cast<double>(hb[i]);
    double d = std::abs(x - y);
    r.max_abs = std::max(r.max_abs, d);
    r.max_rel = std::max(r.max_rel, d / std::max(std::abs(y), 1e-30));
    if (d > atol + rtol * std::abs(y)) r.n_bad++;
  }
  return r;
}

inline void print_compare(const char* stage, const compare_result& r)
{
  std::printf("[compare] %-28s n=%zu  max_abs=%.3e  max_rel=%.3e  n_bad=%zu  -> %s\n",
              stage,
              r.n,
              r.max_abs,
              r.max_rel,
              r.n_bad,
              r.n_bad == 0 ? "MATCH" : "MISMATCH");
}

}  // namespace cuvs::neighbors::ivf_pq::detail

// Helpers of the tests in pq_exp_main.cu.
namespace pq_exp {

inline int env_int(const char* name, int default_value)
{
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return default_value;
  return std::atoi(v);
}

// .fbin files: a header of two uint32 (rows, dim), then rows * dim float32, row-major.
// The dimension of the file.
inline int64_t fbin_dim(const char* path)
{
  std::FILE* f = std::fopen(path, "rb");
  RAFT_EXPECTS(f != nullptr, "cannot open %s", path);
  uint32_t header[2];
  RAFT_EXPECTS(std::fread(header, sizeof(uint32_t), 2, f) == 2, "cannot read the header of %s", path);
  std::fclose(f);
  return header[1];
}

// The one file in the folder of `base_path` whose name starts with `prefix` and ends with `suffix`
// (the queries and the ground truth are stored next to the base file of a dataset).
inline std::string find_sibling(const std::string& base_path, const std::string& prefix, const std::string& suffix)
{
  const std::filesystem::path dir = std::filesystem::path(base_path).parent_path();
  std::vector<std::string> found;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if (name.size() >= prefix.size() + suffix.size() && name.compare(0, prefix.size(), prefix) == 0 &&
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
      found.push_back(entry.path().string());
    }
  }
  RAFT_EXPECTS(found.size() == 1,
               "expected exactly one file %s*%s in %s, found %zu",
               prefix.c_str(),
               suffix.c_str(),
               dir.c_str(),
               found.size());
  return found[0];
}

// The number of rows of the file.
inline int64_t fbin_rows(const char* path)
{
  std::FILE* f = std::fopen(path, "rb");
  RAFT_EXPECTS(f != nullptr, "cannot open %s", path);
  uint32_t header[2];
  RAFT_EXPECTS(std::fread(header, sizeof(uint32_t), 2, f) == 2, "cannot read the header of %s", path);
  std::fclose(f);
  return header[0];
}

// A small .fbin / .ibin file (queries, ground truth), read whole: a header of two uint32
// (rows, cols), then rows * cols 4-byte values (float32 for .fbin, int32 for .ibin).
template <typename T>
inline std::vector<T> bin_read_all(const char* path, int64_t& rows, int64_t& cols)
{
  std::FILE* f = std::fopen(path, "rb");
  RAFT_EXPECTS(f != nullptr, "cannot open %s", path);
  uint32_t header[2];
  RAFT_EXPECTS(std::fread(header, sizeof(uint32_t), 2, f) == 2, "cannot read the header of %s", path);
  rows = header[0];
  cols = header[1];
  std::vector<T> data(size_t(rows) * size_t(cols));
  RAFT_EXPECTS(std::fread(data.data(), sizeof(T), data.size(), f) == data.size(),
               "%s is shorter than its header says",
               path);
  std::fclose(f);
  return data;
}

// Copies the first n_rows rows of the file to the HOST array `out` [n_rows, dim] (like a user of the
// library would hand over the dataset). The file is read in chunks of about 64 MB.
inline void fbin_read(const char* path, int64_t n_rows, int64_t dim, float* out)
{
  std::FILE* f = std::fopen(path, "rb");
  RAFT_EXPECTS(f != nullptr, "cannot open %s", path);
  uint32_t header[2];
  RAFT_EXPECTS(std::fread(header, sizeof(uint32_t), 2, f) == 2, "cannot read the header of %s", path);
  RAFT_EXPECTS(int64_t(header[1]) == dim, "dim mismatch: file %u, expected %ld", header[1], (long)dim);
  RAFT_EXPECTS(n_rows <= int64_t(header[0]),
               "the file has %u rows, %ld requested",
               header[0],
               (long)n_rows);
  // The element size from the size of the file: 4 bytes (float32) or 1 byte (uint8: the bigann/SIFT
  // files are named .fbin but hold uint8). uint8 values are converted to float on the host.
  RAFT_EXPECTS(fseeko(f, 0, SEEK_END) == 0, "cannot seek in %s", path);
  const int64_t file_bytes = ftello(f);
  RAFT_EXPECTS(fseeko(f, 8, SEEK_SET) == 0, "cannot seek in %s", path);
  const int64_t elem_bytes = (file_bytes - 8) / (int64_t(header[0]) * dim);
  RAFT_EXPECTS(8 + int64_t(header[0]) * dim * elem_bytes == file_bytes &&
                 (elem_bytes == 4 || elem_bytes == 1),
               "%s: the size does not match float32 or uint8 elements",
               path);
  const int64_t chunk_rows = std::max<int64_t>(1, (64 << 20) / (dim * sizeof(float)));
  std::vector<float> host(chunk_rows * dim);
  std::vector<uint8_t> host_u8(elem_bytes == 1 ? chunk_rows * dim : 0);
  for (int64_t first = 0; first < n_rows; first += chunk_rows) {
    const int64_t rows = std::min(chunk_rows, n_rows - first);
    if (elem_bytes == 4) {
      RAFT_EXPECTS(std::fread(host.data(), sizeof(float), rows * dim, f) == size_t(rows * dim),
                   "short read from %s",
                   path);
    } else {
      RAFT_EXPECTS(std::fread(host_u8.data(), 1, rows * dim, f) == size_t(rows * dim),
                   "short read from %s",
                   path);
      for (int64_t i = 0; i < rows * dim; i++) {
        host[i] = static_cast<float>(host_u8[i]);
      }
    }
    std::memcpy(out + first * dim, host.data(), size_t(rows * dim) * sizeof(float));
  }
  std::fclose(f);
}

struct stats {
  double mean = 0, stddev = 0, median = 0, min = 0, max = 0;
};

inline stats compute_stats(std::vector<float> v)
{
  stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  double sum = 0;
  for (float x : v) {
    sum += x;
  }
  s.mean = sum / v.size();
  double sq = 0;
  for (float x : v) {
    sq += (x - s.mean) * (x - s.mean);
  }
  s.stddev = v.size() > 1 ? std::sqrt(sq / (v.size() - 1)) : 0.0;
  s.median = v[v.size() / 2];
  s.min    = v.front();
  s.max    = v.back();
  return s;
}

inline void print_stats(const char* what, const char* variant, const stats& s, int n, int warmup)
{
  std::printf(
    "[summary] %-6s %-7s mean=%9.3f ms  std=%7.3f  median=%9.3f  min=%9.3f  max=%9.3f  "
    "(n=%d, warmup=%d)\n",
    what,
    variant,
    s.mean,
    s.stddev,
    s.median,
    s.min,
    s.max,
    n,
    warmup);
}

// recall (top k): the share of the returned neighbors that are among the true k nearest neighbors.
//   returned_ids: [n_queries, num_neighbors]       the ids the search returned for each query (one row per query)
//   true_ids:     [n_queries, true_ids_per_query]  the ids of the true nearest neighbors, closest first (the answer
//                                                  key); only the first num_neighbors columns are used
inline double compute_recall(const std::vector<int64_t>& returned_ids,
                             const std::vector<int32_t>& true_ids,
                             int64_t n_queries,
                             int64_t num_neighbors,
                             int64_t true_ids_per_query)
{
  int64_t n_correct = 0;  // returned neighbors that are among the true nearest neighbors
  for (int64_t query = 0; query < n_queries; query++) {
    const int64_t* returned = returned_ids.data() + query * num_neighbors;  // the ids returned for this query
    const int32_t* truth    = true_ids.data() + query * true_ids_per_query;  // its true nearest neighbors
    for (int64_t i = 0; i < num_neighbors; i++) {
      const bool is_correct = std::find(truth, truth + num_neighbors, returned[i]) != truth + num_neighbors;
      if (is_correct) n_correct++;
    }
  }
  return double(n_correct) / (double(n_queries) * double(num_neighbors));
}

// The mean and the standard deviation (of the sample, with n - 1 in the denominator) of some values.
struct mean_and_std {
  double mean = 0;
  double stdev = 0;
};

inline mean_and_std compute_mean_and_std(const std::vector<double>& values)
{
  const double n = double(values.size());
  double sum     = 0;
  for (double v : values) { sum += v; }
  mean_and_std r;
  r.mean = sum / n;
  double squares = 0;
  for (double v : values) { squares += (v - r.mean) * (v - r.mean); }
  r.stdev = n > 1 ? std::sqrt(squares / (n - 1)) : 0.0;
  return r;
}

// The factor t of a confidence interval, mean +- t * std / sqrt(n): the quantile of Student's t
// distribution with n - 1 degrees of freedom, for a two-sided confidence of 90%, 95% or 99%.
// Only a few n are tabulated.
inline double t_value(int n, int confidence_percent)
{
  struct row {
    int n;
    double t90, t95, t99;
  };
  static const row table[] = {{5, 2.132, 2.776, 4.604},
                              {10, 1.833, 2.262, 3.250},
                              {20, 1.729, 2.093, 2.861},
                              {30, 1.699, 2.045, 2.756}};
  for (const row& r : table) {
    if (r.n == n) {
      if (confidence_percent == 90) return r.t90;
      if (confidence_percent == 95) return r.t95;
      if (confidence_percent == 99) return r.t99;
    }
  }
  RAFT_FAIL("t_value: n = %d (5, 10, 20 or 30) and confidence %d (90, 95 or 99) are not tabulated",
            n,
            confidence_percent);
}

}  // namespace pq_exp
