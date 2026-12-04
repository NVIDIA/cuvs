/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * Update benchmark for Jasper.
 *
 * cuvs-bench only measures build and search, so this standalone executable measures what it
 * cannot: a churn workload of insert and delete cycles. It starts from an index over the first
 * `init_frac` of the dataset and then, in every cycle, inserts the next `insert_frac * n_init`
 * rows and deletes `delete_frac * n_init` live rows. After each cycle it reports the time of
 * every update step and the recall and QPS of a search sweep against exact ground truth over the
 * vectors that are live at that point.
 *
 * Every algorithm sees the same workload, and a vector's ID is its row in the base file:
 *
 *   jasper         extend, remove, then consolidate + compact
 *   cagra          extend into a caller-owned padded buffer; deletes are a bitset filter
 *   cagra_rebuild  rebuilds CAGRA over the live vectors after every cycle (quality reference)
 *   tiered         tiered index over CAGRA (fp32 only): extend, bitset deletes, then compact
 *
 * Search results are reported at two stages per cycle: `updated` (after the inserts and
 * deletes) and `maintained` (after the algorithm's maintenance step, if it has one).
 */

#include <cuvs/core/bitset.hpp>
#include <cuvs/distance/distance.hpp>
#include <cuvs/neighbors/brute_force.hpp>
#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/common.hpp>
#include <cuvs/neighbors/jasper.hpp>
#include <cuvs/neighbors/tiered_index.hpp>

#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/core/device_resources.hpp>
#include <raft/core/error.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/util/cudart_utils.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using cuvs::distance::DistanceType;
namespace nb = cuvs::neighbors;

// ------------------------------------------------------------------------------------------------
// Options
// ------------------------------------------------------------------------------------------------

struct options {
  std::string base;
  std::string queries;
  std::string out          = "jasper_update.csv";
  std::string metric       = "l2";
  int64_t max_rows         = 0;  // 0 = whole base file
  int64_t n_queries        = 10000;
  double init_frac         = 0.5;
  int cycles               = 5;
  double insert_frac       = 0.05;  // per cycle, as a fraction of the initial size
  double delete_frac       = 0.05;  // per cycle, as a fraction of the initial size
  std::string delete_order = "random";
  uint32_t k               = 10;
  std::vector<std::string> algos{"jasper", "cagra", "cagra_rebuild", "tiered"};
  uint32_t jasper_degree     = 64;
  uint32_t jasper_build_beam = 128;
  float jasper_alpha         = 1.2f;
  float jasper_cons_alpha    = 0.0f;  // 0 = same as jasper_alpha
  uint32_t jasper_passes     = 2;
  uint32_t jasper_max_batch  = 0;
  std::vector<uint32_t> jasper_beams{32, 64, 128, 256};
  uint32_t cagra_degree       = 64;
  uint32_t cagra_inter_degree = 128;
  std::vector<uint32_t> cagra_itopk{32, 64, 128, 256};
  int search_reps = 3;
  uint64_t seed   = 42;
  bool pool       = true;
};

void usage()
{
  std::cerr
    << "Usage: CUVS_JASPER_UPDATE_BENCH --base base.fbin --queries query.fbin [options]\n"
       "  --out FILE              CSV output (default jasper_update.csv)\n"
       "  --metric l2|ip          distance (default l2)\n"
       "  --max-rows N            use only the first N base rows (default all)\n"
       "  --n-queries N           queries to use (default 10000)\n"
       "  --init-frac F           fraction of rows in the initial build (default 0.5)\n"
       "  --cycles N              insert/delete cycles (default 5)\n"
       "  --insert-frac F         rows inserted per cycle, fraction of initial size (0.05)\n"
       "  --delete-frac F         rows deleted per cycle, fraction of initial size (0.05)\n"
       "  --delete-order random|oldest   which live rows to delete (default random)\n"
       "  --k N                   neighbors per query (default 10)\n"
       "  --algos LIST            comma list of jasper,cagra,cagra_rebuild,tiered\n"
       "  --jasper-degree N       graph degree 16|32|64 (default 64)\n"
       "  --jasper-build-beam N   build/extend beam width (default 128)\n"
       "  --jasper-alpha F        robust-prune alpha (default 1.2)\n"
       "  --jasper-consolidate-alpha F  alpha for consolidate (default: --jasper-alpha)\n"
       "  --jasper-passes N       build passes; the first uses alpha 1.0 when N > 1 (default 2)\n"
       "  --jasper-max-batch N    max insertion batch, 0 = auto (default 0)\n"
       "  --jasper-beams LIST     search beam widths (default 32,64,128,256)\n"
       "  --cagra-degree N        CAGRA graph degree (default 64)\n"
       "  --cagra-inter-degree N  CAGRA intermediate degree (default 128)\n"
       "  --cagra-itopk LIST      CAGRA itopk sizes (default 32,64,128,256)\n"
       "  --search-reps N         timed repetitions per search point (default 3)\n"
       "  --seed N                RNG seed for deletions (default 42)\n"
       "  --no-pool               do not install an RMM pool\n";
}

template <typename T>
auto parse_list(const std::string& s) -> std::vector<T>
{
  std::vector<T> out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) { continue; }
    if constexpr (std::is_same_v<T, std::string>) {
      out.push_back(item);
    } else {
      out.push_back(static_cast<T>(std::stoul(item)));
    }
  }
  return out;
}

auto parse_options(int argc, char** argv) -> options
{
  options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--no-pool") {
      o.pool = false;
      continue;
    }
    if (a == "-h" || a == "--help") {
      usage();
      std::exit(0);
    }
    if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + a); }
    const std::string v = argv[++i];
    if (a == "--base") {
      o.base = v;
    } else if (a == "--queries") {
      o.queries = v;
    } else if (a == "--out") {
      o.out = v;
    } else if (a == "--metric") {
      o.metric = v;
    } else if (a == "--max-rows") {
      o.max_rows = std::stoll(v);
    } else if (a == "--n-queries") {
      o.n_queries = std::stoll(v);
    } else if (a == "--init-frac") {
      o.init_frac = std::stod(v);
    } else if (a == "--cycles") {
      o.cycles = std::stoi(v);
    } else if (a == "--insert-frac") {
      o.insert_frac = std::stod(v);
    } else if (a == "--delete-frac") {
      o.delete_frac = std::stod(v);
    } else if (a == "--delete-order") {
      o.delete_order = v;
    } else if (a == "--k") {
      o.k = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--algos") {
      o.algos = parse_list<std::string>(v);
    } else if (a == "--jasper-degree") {
      o.jasper_degree = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--jasper-build-beam") {
      o.jasper_build_beam = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--jasper-alpha") {
      o.jasper_alpha = std::stof(v);
    } else if (a == "--jasper-consolidate-alpha") {
      o.jasper_cons_alpha = std::stof(v);
    } else if (a == "--jasper-passes") {
      o.jasper_passes = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--jasper-max-batch") {
      o.jasper_max_batch = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--jasper-beams") {
      o.jasper_beams = parse_list<uint32_t>(v);
    } else if (a == "--cagra-degree") {
      o.cagra_degree = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--cagra-inter-degree") {
      o.cagra_inter_degree = static_cast<uint32_t>(std::stoul(v));
    } else if (a == "--cagra-itopk") {
      o.cagra_itopk = parse_list<uint32_t>(v);
    } else if (a == "--search-reps") {
      o.search_reps = std::stoi(v);
    } else if (a == "--seed") {
      o.seed = std::stoull(v);
    } else {
      throw std::invalid_argument("unknown option " + a);
    }
  }
  if (o.base.empty() || o.queries.empty()) {
    usage();
    throw std::invalid_argument("--base and --queries are required");
  }
  if (o.metric != "l2" && o.metric != "ip") {
    throw std::invalid_argument("--metric must be l2 or ip");
  }
  if (o.delete_order != "random" && o.delete_order != "oldest") {
    throw std::invalid_argument("--delete-order must be random or oldest");
  }
  return o;
}

// ------------------------------------------------------------------------------------------------
// Data
// ------------------------------------------------------------------------------------------------

/** Reads up to `max_rows` rows of a `.fbin` file (int32 rows, int32 dim, then float32 data). */
auto load_fbin(const std::string& path, int64_t max_rows, int64_t* n_rows, int64_t* dim)
  -> std::vector<float>
{
  std::ifstream f(path, std::ios::binary);
  if (!f) { throw std::runtime_error("cannot open " + path); }
  int32_t header[2] = {0, 0};
  f.read(reinterpret_cast<char*>(header), sizeof(header));
  if (!f || header[0] <= 0 || header[1] <= 0) {
    throw std::runtime_error("bad .fbin header in " + path);
  }
  int64_t rows = header[0];
  if (max_rows > 0) { rows = std::min<int64_t>(rows, max_rows); }
  *n_rows = rows;
  *dim    = header[1];
  std::vector<float> data(static_cast<size_t>(rows) * static_cast<size_t>(header[1]));
  f.read(reinterpret_cast<char*>(data.data()),
         static_cast<std::streamsize>(data.size() * sizeof(float)));
  if (!f) { throw std::runtime_error("short read from " + path); }
  return data;
}

__global__ void float_to_half_kernel(const float* in, half* out, int64_t n)
{
  const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += stride) {
    out[i] = __float2half(in[i]);
  }
}

/** dst[i, :dim] = src[rows[i], :dim], one block per output row. */
template <typename T>
__global__ void gather_rows_kernel(
  const T* src, int64_t src_ld, const uint32_t* rows, int64_t dim, T* dst, int64_t dst_ld)
{
  const int64_t i = blockIdx.x;
  const int64_t r = rows[i];
  for (int64_t d = threadIdx.x; d < dim; d += blockDim.x) {
    dst[i * dst_ld + d] = src[r * src_ld + d];
  }
}

void to_half(cudaStream_t stream, const float* in, half* out, int64_t n)
{
  if (n == 0) { return; }
  const int64_t blocks = std::min<int64_t>((n + 255) / 256, 65536);
  float_to_half_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(in, out, n);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

template <typename T>
void gather_rows(cudaStream_t stream,
                 const T* src,
                 int64_t src_ld,
                 const uint32_t* rows,
                 int64_t n,
                 int64_t dim,
                 T* dst,
                 int64_t dst_ld)
{
  if (n == 0) { return; }
  gather_rows_kernel<T>
    <<<static_cast<unsigned>(n), 128, 0, stream>>>(src, src_ld, rows, dim, dst, dst_ld);
  RAFT_CUDA_TRY(cudaPeekAtLastError());
}

// ------------------------------------------------------------------------------------------------
// Workload: the same insert/delete schedule for every algorithm
// ------------------------------------------------------------------------------------------------

struct cycle_plan {
  int64_t insert_begin = 0;
  int64_t insert_end   = 0;
  std::vector<uint32_t> deleted;  // sorted
};

struct workload {
  int64_t n_init = 0;
  std::vector<cycle_plan> cycles;           // cycles[0] is the initial build
  std::vector<std::vector<uint32_t>> live;  // live IDs after each cycle
  std::vector<std::vector<uint32_t>> gt;    // ground truth after each cycle (lazy)
};

auto make_workload(const options& o, int64_t n_pool) -> workload
{
  workload w;
  w.n_init            = static_cast<int64_t>(o.init_frac * static_cast<double>(n_pool));
  const int64_t n_ins = static_cast<int64_t>(o.insert_frac * static_cast<double>(w.n_init));
  const int64_t n_del = static_cast<int64_t>(o.delete_frac * static_cast<double>(w.n_init));
  if (w.n_init <= 0) { throw std::invalid_argument("initial build is empty"); }
  if (w.n_init + o.cycles * n_ins > n_pool) {
    throw std::invalid_argument("not enough rows: need n_init + cycles * n_insert = " +
                                std::to_string(w.n_init + o.cycles * n_ins) + ", have " +
                                std::to_string(n_pool));
  }

  std::mt19937_64 rng(o.seed);
  std::vector<uint32_t> live(static_cast<size_t>(w.n_init));
  for (int64_t i = 0; i < w.n_init; ++i) {
    live[i] = static_cast<uint32_t>(i);
  }
  w.cycles.push_back(cycle_plan{0, w.n_init, {}});
  w.live.push_back(live);

  int64_t cursor = w.n_init;
  for (int c = 1; c <= o.cycles; ++c) {
    cycle_plan p;
    p.insert_begin = cursor;
    p.insert_end   = cursor + n_ins;
    for (int64_t i = p.insert_begin; i < p.insert_end; ++i) {
      live.push_back(static_cast<uint32_t>(i));
    }
    cursor = p.insert_end;

    const auto m = static_cast<size_t>(std::min<int64_t>(n_del, static_cast<int64_t>(live.size())));
    if (o.delete_order == "random") {
      for (size_t i = 0; i < m; ++i) {
        const size_t j = i + static_cast<size_t>(rng() % (live.size() - i));
        std::swap(live[i], live[j]);
      }
    }
    // `oldest` keeps `live` in insertion order, so its front holds the oldest rows.
    p.deleted.assign(live.begin(), live.begin() + static_cast<std::ptrdiff_t>(m));
    live.erase(live.begin(), live.begin() + static_cast<std::ptrdiff_t>(m));
    std::sort(p.deleted.begin(), p.deleted.end());
    w.cycles.push_back(std::move(p));
    w.live.push_back(live);
  }
  w.gt.resize(w.live.size());
  return w;
}

// ------------------------------------------------------------------------------------------------
// Measurement helpers
// ------------------------------------------------------------------------------------------------

struct stopwatch {
  std::chrono::steady_clock::time_point t0;
  void start()
  {
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    t0 = std::chrono::steady_clock::now();
  }
  auto stop() -> double
  {
    RAFT_CUDA_TRY(cudaDeviceSynchronize());
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  }
};

struct reporter {
  std::ofstream csv;

  explicit reporter(const std::string& path) : csv(path)
  {
    if (!csv) { throw std::runtime_error("cannot write " + path); }
    csv << "algo,cycle,kind,event,param,n_live,rows,seconds,rows_per_s,recall,qps\n";
  }

  void comment(const std::string& line)
  {
    csv << "# " << line << "\n";
    std::cout << "# " << line << "\n";
  }

  void update(const std::string& algo,
              int cycle,
              const std::string& event,
              int64_t n_live,
              int64_t rows,
              double seconds)
  {
    const double rate = seconds > 0 ? static_cast<double>(rows) / seconds : 0.0;
    csv << algo << "," << cycle << ",update," << event << ",," << n_live << "," << rows << ","
        << seconds << "," << rate << ",,\n";
    csv.flush();
    std::printf("%-14s cycle %2d  %-12s rows %10ld  %9.3f s  %12.0f rows/s\n",
                algo.c_str(),
                cycle,
                event.c_str(),
                static_cast<long>(rows),
                seconds,
                rate);
  }

  void search(const std::string& algo,
              int cycle,
              const std::string& stage,
              const std::string& param,
              int64_t n_live,
              double recall,
              double qps)
  {
    csv << algo << "," << cycle << ",search," << stage << "," << param << "," << n_live << ",,,,"
        << recall << "," << qps << "\n";
    csv.flush();
    std::printf("%-14s cycle %2d  %-12s %-12s recall %.4f  %12.0f QPS\n",
                algo.c_str(),
                cycle,
                stage.c_str(),
                param.c_str(),
                recall,
                qps);
  }
};

auto recall_at_k(const std::vector<uint32_t>& gt,
                 const std::vector<uint32_t>& got,
                 int64_t nq,
                 uint32_t k) -> double
{
  size_t hits = 0;
  std::vector<uint32_t> row(k);
  for (int64_t q = 0; q < nq; ++q) {
    std::copy(gt.begin() + q * k, gt.begin() + (q + 1) * k, row.begin());
    std::sort(row.begin(), row.end());
    for (uint32_t j = 0; j < k; ++j) {
      if (std::binary_search(row.begin(), row.end(), got[q * k + j])) { ++hits; }
    }
  }
  return static_cast<double>(hits) / static_cast<double>(nq * k);
}

/** A device bitset over the first `n_bits` IDs with the bits of deleted IDs cleared. */
struct deleted_bitset {
  std::vector<uint32_t> host;
  rmm::device_uvector<uint32_t> dev;

  deleted_bitset(raft::resources const& res, int64_t capacity)
    : host(static_cast<size_t>((capacity + 31) / 32), 0xFFFFFFFFu),
      dev(host.size(), raft::resource::get_cuda_stream(res))
  {
  }

  void erase(const std::vector<uint32_t>& ids)
  {
    for (auto id : ids) {
      host[id / 32] &= ~(1u << (id % 32));
    }
  }

  void upload(cudaStream_t stream)
  {
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      dev.data(), host.data(), host.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  }

  auto filter(int64_t n_bits) -> nb::filtering::bitset_filter<uint32_t, int64_t>
  {
    return nb::filtering::bitset_filter<uint32_t, int64_t>(
      cuvs::core::bitset_view<uint32_t, int64_t>(dev.data(), n_bits));
  }
};

// ------------------------------------------------------------------------------------------------
// Shared benchmark state
// ------------------------------------------------------------------------------------------------

struct bench_data {
  int64_t n_pool = 0;
  int64_t dim    = 0;
  int64_t nq     = 0;
  DistanceType metric;
  raft::device_matrix<float, int64_t> pool_f;
  raft::device_matrix<half, int64_t> pool_h;
  raft::device_matrix<float, int64_t> queries_f;
  raft::device_matrix<half, int64_t> queries_h;

  bench_data(raft::resources const& res, int64_t n, int64_t d, int64_t q, DistanceType m)
    : n_pool(n),
      dim(d),
      nq(q),
      metric(m),
      pool_f(raft::make_device_matrix<float, int64_t>(res, n, d)),
      pool_h(raft::make_device_matrix<half, int64_t>(res, n, d)),
      queries_f(raft::make_device_matrix<float, int64_t>(res, q, d)),
      queries_h(raft::make_device_matrix<half, int64_t>(res, q, d))
  {
  }

  auto rows_h(int64_t begin, int64_t end) const
  {
    return raft::make_device_matrix_view<const half, int64_t>(
      pool_h.data_handle() + begin * dim, end - begin, dim);
  }
  auto rows_f(int64_t begin, int64_t end) const
  {
    return raft::make_device_matrix_view<const float, int64_t>(
      pool_f.data_handle() + begin * dim, end - begin, dim);
  }
};

/** Exact top-k over the live vectors of cycle `c`, as IDs; computed once and cached. */
auto ground_truth(raft::resources const& res, const bench_data& d, workload& w, int c, uint32_t k)
  -> const std::vector<uint32_t>&
{
  auto& gt = w.gt[c];
  if (!gt.empty()) { return gt; }
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const auto& live    = w.live[c];
  const auto n_live   = static_cast<int64_t>(live.size());
  rmm::device_uvector<uint32_t> live_d(live.size(), raft::resource::get_cuda_stream(res));
  RAFT_CUDA_TRY(cudaMemcpyAsync(
    live_d.data(), live.data(), live.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
  auto gathered = raft::make_device_matrix<float, int64_t>(res, n_live, d.dim);
  gather_rows(stream,
              d.pool_f.data_handle(),
              d.dim,
              live_d.data(),
              n_live,
              d.dim,
              gathered.data_handle(),
              d.dim);

  nb::brute_force::index_params bp;
  bp.metric     = d.metric;
  auto bf_index = nb::brute_force::build(res, bp, raft::make_const_mdspan(gathered.view()));
  auto nbrs     = raft::make_device_matrix<int64_t, int64_t>(res, d.nq, k);
  auto dists    = raft::make_device_matrix<float, int64_t>(res, d.nq, k);
  nb::brute_force::search(res,
                          nb::brute_force::search_params{},
                          bf_index,
                          raft::make_const_mdspan(d.queries_f.view()),
                          nbrs.view(),
                          dists.view());
  std::vector<int64_t> rows(static_cast<size_t>(d.nq) * k);
  RAFT_CUDA_TRY(cudaMemcpyAsync(rows.data(),
                                nbrs.data_handle(),
                                rows.size() * sizeof(int64_t),
                                cudaMemcpyDeviceToHost,
                                stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  gt.resize(rows.size());
  for (size_t i = 0; i < rows.size(); ++i) {
    gt[i] = rows[i] >= 0 ? live[static_cast<size_t>(rows[i])] : 0xFFFFFFFFu;
  }
  return gt;
}

/**
 * Runs `search(param)` once to read the result IDs (via `fetch()`), then `reps` more times to
 * time it, and reports recall and QPS.
 */
template <typename SearchFn, typename FetchFn>
void sweep(reporter& rep,
           raft::resources const& res,
           const options& o,
           const bench_data& d,
           workload& w,
           const std::string& algo,
           int cycle,
           const std::string& stage,
           const std::string& param_name,
           const std::vector<uint32_t>& params,
           SearchFn search,
           FetchFn fetch)
{
  const auto& gt = ground_truth(res, d, w, cycle, o.k);
  for (auto p : params) {
    search(p);
    const std::vector<uint32_t> got = fetch();
    const double recall             = recall_at_k(gt, got, d.nq, o.k);
    stopwatch sw;
    sw.start();
    for (int r = 0; r < o.search_reps; ++r) {
      search(p);
    }
    const double t   = sw.stop();
    const double qps = t > 0 ? static_cast<double>(d.nq) * o.search_reps / t : 0.0;
    rep.search(algo,
               cycle,
               stage,
               param_name + "=" + std::to_string(p),
               static_cast<int64_t>(w.live[cycle].size()),
               recall,
               qps);
  }
}

template <typename IdT>
auto fetch_ids(cudaStream_t stream, const IdT* dev, size_t n) -> std::vector<uint32_t>
{
  std::vector<IdT> host(n);
  RAFT_CUDA_TRY(cudaMemcpyAsync(host.data(), dev, n * sizeof(IdT), cudaMemcpyDeviceToHost, stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  if constexpr (std::is_same_v<IdT, uint32_t>) {
    return host;
  } else {
    std::vector<uint32_t> out(n);
    for (size_t i = 0; i < n; ++i) {
      out[i] = host[i] < 0 ? 0xFFFFFFFFu : static_cast<uint32_t>(host[i]);
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------------
// Jasper
// ------------------------------------------------------------------------------------------------

/** Per row of a [n_rows, degree] edge list: add its edge count to out[0], and 1 to out[1] if full.
 */
__global__ void graph_stats_kernel(const uint32_t* graph,
                                   int64_t n_rows,
                                   uint32_t degree,
                                   unsigned long long* out)
{
  const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (row >= n_rows) { return; }
  const uint32_t* edges = graph + row * degree;
  uint32_t n            = 0;
  for (uint32_t j = 0; j < degree; ++j) {
    n += edges[j] != std::numeric_limits<uint32_t>::max() ? 1u : 0u;
  }
  atomicAdd(&out[0], static_cast<unsigned long long>(n));
  if (n == degree) { atomicAdd(&out[1], 1ull); }
}

/** Log the mean out-degree, the share of full edge lists, and the entry point of a Jasper index. */
template <typename IndexT>
void report_graph_stats(
  raft::resources const& res, const IndexT& idx, int cycle, const std::string& stage, reporter& rep)
{
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();
  const auto g        = idx.graph();
  const int64_t n     = g.extent(0);
  if (n == 0) { return; }
  rmm::device_uvector<unsigned long long> out(2, raft::resource::get_cuda_stream(res));
  RAFT_CUDA_TRY(cudaMemsetAsync(out.data(), 0, 2 * sizeof(unsigned long long), stream));
  constexpr int kBlock = 256;
  graph_stats_kernel<<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
    g.data_handle(), n, static_cast<uint32_t>(g.extent(1)), out.data());
  RAFT_CUDA_TRY(cudaPeekAtLastError());
  unsigned long long h[2];
  RAFT_CUDA_TRY(cudaMemcpyAsync(h, out.data(), sizeof(h), cudaMemcpyDeviceToHost, stream));
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  std::ostringstream s;
  s << "graph cycle=" << cycle << " stage=" << stage << " slots=" << n << " live=" << idx.size()
    << " mean_degree=" << static_cast<double>(h[0]) / static_cast<double>(n)
    << " full_frac=" << static_cast<double>(h[1]) / static_cast<double>(n)
    << " medoid=" << idx.medoid();
  rep.comment(s.str());
}

void run_jasper(
  raft::resources const& res, const options& o, const bench_data& d, workload& w, reporter& rep)
{
  using jasper_index     = nb::jasper::index<half, uint32_t>;
  const std::string algo = "jasper";
  cudaStream_t stream    = raft::resource::get_cuda_stream(res).get();

  nb::jasper::index_params ip;
  ip.metric           = d.metric;
  ip.graph_degree     = o.jasper_degree;
  ip.build_beam_width = o.jasper_build_beam;
  ip.alpha            = o.jasper_alpha;
  ip.build_passes     = o.jasper_passes;
  ip.max_batch_size   = o.jasper_max_batch;

  stopwatch sw;
  sw.start();
  auto idx = std::make_unique<jasper_index>(nb::jasper::build(res, ip, d.rows_h(0, w.n_init)));
  rep.update(algo, 0, "build", w.n_init, w.n_init, sw.stop());
  report_graph_stats(res, *idx, 0, "build", rep);

  auto nbrs   = raft::make_device_matrix<uint32_t, int64_t>(res, d.nq, o.k);
  auto dists  = raft::make_device_matrix<float, int64_t>(res, d.nq, o.k);
  auto search = [&](uint32_t beam) {
    nb::jasper::search_params sp;
    sp.beam_width = std::max(beam, o.k);
    nb::jasper::search(
      res, sp, *idx, raft::make_const_mdspan(d.queries_h.view()), nbrs.view(), dists.view());
  };
  auto fetch = [&]() {
    return fetch_ids(stream, nbrs.data_handle(), static_cast<size_t>(d.nq) * o.k);
  };
  sweep(rep, res, o, d, w, algo, 0, "maintained", "beam", o.jasper_beams, search, fetch);

  nb::jasper::extend_params ep;
  ep.alpha          = o.jasper_alpha;
  ep.beam_width     = o.jasper_build_beam;
  ep.max_batch_size = o.jasper_max_batch;
  nb::jasper::consolidate_params cp;
  cp.alpha = o.jasper_cons_alpha > 0.0f ? o.jasper_cons_alpha : o.jasper_alpha;

  for (int c = 1; c <= o.cycles; ++c) {
    const auto& p      = w.cycles[c];
    const int64_t n_in = p.insert_end - p.insert_begin;
    const auto n_live  = static_cast<int64_t>(w.live[c].size());
    // IDs are assigned in order and never reused, so the new rows get IDs equal to their rows.
    RAFT_EXPECTS(static_cast<int64_t>(idx->next_id()) == p.insert_begin,
                 "Jasper ID %ld does not match base row %ld",
                 static_cast<long>(idx->next_id()),
                 static_cast<long>(p.insert_begin));

    auto new_ids = raft::make_device_vector<uint32_t, int64_t>(res, n_in);
    sw.start();
    nb::jasper::extend(res, ep, d.rows_h(p.insert_begin, p.insert_end), new_ids.view(), idx.get());
    rep.update(algo, c, "insert", n_live, n_in, sw.stop());
    report_graph_stats(res, *idx, c, "insert", rep);

    auto del =
      raft::make_device_vector<uint32_t, int64_t>(res, static_cast<int64_t>(p.deleted.size()));
    RAFT_CUDA_TRY(cudaMemcpyAsync(del.data_handle(),
                                  p.deleted.data(),
                                  p.deleted.size() * sizeof(uint32_t),
                                  cudaMemcpyHostToDevice,
                                  stream));
    sw.start();
    nb::jasper::remove(res, raft::make_const_mdspan(del.view()), idx.get());
    rep.update(algo, c, "delete", n_live, static_cast<int64_t>(p.deleted.size()), sw.stop());

    sweep(rep, res, o, d, w, algo, c, "updated", "beam", o.jasper_beams, search, fetch);

    const int64_t n_deleted = idx->n_deleted();
    sw.start();
    nb::jasper::consolidate(res, cp, idx.get());
    rep.update(algo, c, "consolidate", n_live, n_deleted, sw.stop());
    sw.start();
    nb::jasper::compact(res, idx.get());
    rep.update(algo, c, "compact", n_live, n_deleted, sw.stop());
    report_graph_stats(res, *idx, c, "maintained", rep);

    sweep(rep, res, o, d, w, algo, c, "maintained", "beam", o.jasper_beams, search, fetch);
    std::printf("jasper         cycle %2d  slots %ld  capacity %ld\n",
                c,
                static_cast<long>(idx->n_slots()),
                static_cast<long>(idx->capacity()));
  }
}

// ------------------------------------------------------------------------------------------------
// CAGRA: caller-owned padded buffer, extend, deletes as a bitset filter
// ------------------------------------------------------------------------------------------------

struct padded_buffer {
  int64_t dim;
  int64_t stride;
  raft::device_matrix<half, int64_t> buf;

  padded_buffer(raft::resources const& res, int64_t rows, int64_t d)
    : dim(d),
      stride(nb::cagra_required_row_width<half>(static_cast<uint32_t>(d))),
      buf(raft::make_device_matrix<half, int64_t>(res, std::max<int64_t>(rows, 1), stride))
  {
    RAFT_CUDA_TRY(cudaMemsetAsync(buf.data_handle(),
                                  0,
                                  static_cast<size_t>(buf.size()) * sizeof(half),
                                  raft::resource::get_cuda_stream(res).get()));
  }

  /** Copies dense rows [begin, end) of `src` into rows [begin, end) of the buffer. */
  void copy_rows(cudaStream_t stream, const half* src, int64_t begin, int64_t end)
  {
    if (end <= begin) { return; }
    RAFT_CUDA_TRY(cudaMemcpy2DAsync(buf.data_handle() + begin * stride,
                                    stride * sizeof(half),
                                    src + begin * dim,
                                    dim * sizeof(half),
                                    dim * sizeof(half),
                                    end - begin,
                                    cudaMemcpyDeviceToDevice,
                                    stream));
  }

  auto view(raft::resources const& res, int64_t n_rows) const
  {
    return nb::make_device_padded_dataset_view(
      res,
      raft::make_device_strided_matrix_view<const half, int64_t>(
        buf.data_handle(), n_rows, dim, stride));
  }
};

auto cagra_build_params(const options& o, DistanceType metric) -> nb::cagra::index_params
{
  nb::cagra::index_params cp;
  cp.metric                    = metric;
  cp.graph_degree              = o.cagra_degree;
  cp.intermediate_graph_degree = o.cagra_inter_degree;
  return cp;
}

void run_cagra(
  raft::resources const& res, const options& o, const bench_data& d, workload& w, reporter& rep)
{
  using cagra_index      = nb::cagra::device_padded_index<half, uint32_t>;
  const std::string algo = "cagra";
  cudaStream_t stream    = raft::resource::get_cuda_stream(res).get();

  padded_buffer data(res, d.n_pool, d.dim);
  deleted_bitset alive(res, d.n_pool);
  alive.upload(stream);

  stopwatch sw;
  sw.start();
  data.copy_rows(stream, d.pool_h.data_handle(), 0, w.n_init);
  auto idx = std::make_unique<cagra_index>(
    nb::cagra::build(res, cagra_build_params(o, d.metric), data.view(res, w.n_init)));
  rep.update(algo, 0, "build", w.n_init, w.n_init, sw.stop());

  int64_t n_rows = w.n_init;
  auto nbrs      = raft::make_device_matrix<uint32_t, int64_t>(res, d.nq, o.k);
  auto dists     = raft::make_device_matrix<float, int64_t>(res, d.nq, o.k);
  auto search    = [&](uint32_t itopk) {
    nb::cagra::search_params sp;
    sp.itopk_size = std::max(itopk, o.k);
    nb::cagra::search(res,
                      sp,
                      *idx,
                      raft::make_const_mdspan(d.queries_h.view()),
                      nbrs.view(),
                      dists.view(),
                      alive.filter(n_rows));
  };
  auto fetch = [&]() {
    return fetch_ids(stream, nbrs.data_handle(), static_cast<size_t>(d.nq) * o.k);
  };
  sweep(rep, res, o, d, w, algo, 0, "maintained", "itopk", o.cagra_itopk, search, fetch);

  for (int c = 1; c <= o.cycles; ++c) {
    const auto& p      = w.cycles[c];
    const int64_t n_in = p.insert_end - p.insert_begin;
    const auto n_live  = static_cast<int64_t>(w.live[c].size());

    sw.start();
    data.copy_rows(stream, d.pool_h.data_handle(), p.insert_begin, p.insert_end);
    nb::cagra::extend(
      res, nb::cagra::extend_params{}, data.view(res, p.insert_end), p.insert_begin, *idx);
    rep.update(algo, c, "insert", n_live, n_in, sw.stop());
    n_rows = p.insert_end;

    sw.start();
    alive.erase(p.deleted);
    alive.upload(stream);
    rep.update(algo, c, "delete", n_live, static_cast<int64_t>(p.deleted.size()), sw.stop());

    // CAGRA has no repair step: deleted rows stay in the graph and are filtered at search time.
    sweep(rep, res, o, d, w, algo, c, "updated", "itopk", o.cagra_itopk, search, fetch);
  }
}

// ------------------------------------------------------------------------------------------------
// CAGRA rebuilt over the live vectors after every cycle (quality and cost reference)
// ------------------------------------------------------------------------------------------------

void run_cagra_rebuild(
  raft::resources const& res, const options& o, const bench_data& d, workload& w, reporter& rep)
{
  using cagra_index      = nb::cagra::device_padded_index<half, uint32_t>;
  const std::string algo = "cagra_rebuild";
  cudaStream_t stream    = raft::resource::get_cuda_stream(res).get();

  auto nbrs  = raft::make_device_matrix<uint32_t, int64_t>(res, d.nq, o.k);
  auto dists = raft::make_device_matrix<float, int64_t>(res, d.nq, o.k);

  for (int c = 0; c <= o.cycles; ++c) {
    const auto& live  = w.live[c];
    const auto n_live = static_cast<int64_t>(live.size());

    stopwatch sw;
    sw.start();
    rmm::device_uvector<uint32_t> live_d(live.size(), raft::resource::get_cuda_stream(res));
    RAFT_CUDA_TRY(cudaMemcpyAsync(
      live_d.data(), live.data(), live.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
    padded_buffer data(res, n_live, d.dim);
    gather_rows(stream,
                d.pool_h.data_handle(),
                d.dim,
                live_d.data(),
                n_live,
                d.dim,
                data.buf.data_handle(),
                data.stride);
    auto idx = std::make_unique<cagra_index>(
      nb::cagra::build(res, cagra_build_params(o, d.metric), data.view(res, n_live)));
    rep.update(algo, c, c == 0 ? "build" : "rebuild", n_live, n_live, sw.stop());

    auto search = [&](uint32_t itopk) {
      nb::cagra::search_params sp;
      sp.itopk_size = std::max(itopk, o.k);
      nb::cagra::search(
        res, sp, *idx, raft::make_const_mdspan(d.queries_h.view()), nbrs.view(), dists.view());
    };
    // Results are rows of the gathered buffer; map them back to IDs.
    auto fetch = [&]() {
      auto rows = fetch_ids(stream, nbrs.data_handle(), static_cast<size_t>(d.nq) * o.k);
      for (auto& r : rows) {
        r = r < live.size() ? live[r] : 0xFFFFFFFFu;
      }
      return rows;
    };
    sweep(rep, res, o, d, w, algo, c, "maintained", "itopk", o.cagra_itopk, search, fetch);
  }
}

// ------------------------------------------------------------------------------------------------
// Tiered index over CAGRA (fp32 only)
// ------------------------------------------------------------------------------------------------

void run_tiered(
  raft::resources const& res, const options& o, const bench_data& d, workload& w, reporter& rep)
{
  const std::string algo = "tiered";
  cudaStream_t stream    = raft::resource::get_cuda_stream(res).get();

  nb::tiered_index::index_params<nb::cagra::index_params> tp;
  tp.metric                    = d.metric;
  tp.graph_degree              = o.cagra_degree;
  tp.intermediate_graph_degree = o.cagra_inter_degree;

  // Use the padded CAGRA tier: tiered_index::search on the standard tier makes an owning padded
  // copy of the whole dataset on every call, and throws when the rows are already aligned. The
  // padded tier views the tiered storage in place, so its rows (dim floats) must be 16-byte
  // aligned.
  if (nb::cagra_required_row_width<float>(static_cast<uint32_t>(d.dim)) !=
      static_cast<uint32_t>(d.dim)) {
    std::cerr << "tiered: skipped, dim " << d.dim
              << " is not a multiple of 4 (the padded CAGRA tier needs aligned rows)\n";
    return;
  }

  deleted_bitset alive(res, d.n_pool);
  alive.upload(stream);

  stopwatch sw;
  sw.start();
  auto idx = nb::tiered_index::build(
    res, tp, nb::make_device_padded_dataset_view(res, d.rows_f(0, w.n_init)));
  rep.update(algo, 0, "build", w.n_init, w.n_init, sw.stop());

  int64_t n_rows = w.n_init;
  auto nbrs      = raft::make_device_matrix<int64_t, int64_t>(res, d.nq, o.k);
  auto dists     = raft::make_device_matrix<float, int64_t>(res, d.nq, o.k);
  auto search    = [&](uint32_t itopk) {
    nb::cagra::search_params sp;
    sp.itopk_size = std::max(itopk, o.k);
    nb::tiered_index::search(res,
                             sp,
                             idx,
                             raft::make_const_mdspan(d.queries_f.view()),
                             nbrs.view(),
                             dists.view(),
                             alive.filter(n_rows));
  };
  auto fetch = [&]() {
    return fetch_ids(stream, nbrs.data_handle(), static_cast<size_t>(d.nq) * o.k);
  };
  sweep(rep, res, o, d, w, algo, 0, "maintained", "itopk", o.cagra_itopk, search, fetch);

  for (int c = 1; c <= o.cycles; ++c) {
    const auto& p      = w.cycles[c];
    const int64_t n_in = p.insert_end - p.insert_begin;
    const auto n_live  = static_cast<int64_t>(w.live[c].size());

    sw.start();
    nb::tiered_index::extend(res, d.rows_f(p.insert_begin, p.insert_end), &idx);
    rep.update(algo, c, "insert", n_live, n_in, sw.stop());
    n_rows = p.insert_end;

    sw.start();
    alive.erase(p.deleted);
    alive.upload(stream);
    rep.update(algo, c, "delete", n_live, static_cast<int64_t>(p.deleted.size()), sw.stop());

    sweep(rep, res, o, d, w, algo, c, "updated", "itopk", o.cagra_itopk, search, fetch);

    // Compact rebuilds the ANN tier over every row; deleted rows remain and stay filtered.
    sw.start();
    nb::tiered_index::compact(res, &idx);
    rep.update(algo, c, "compact", n_live, n_rows, sw.stop());

    sweep(rep, res, o, d, w, algo, c, "maintained", "itopk", o.cagra_itopk, search, fetch);
  }
}

// ------------------------------------------------------------------------------------------------

void run(const options& o)
{
  raft::device_resources res;
  cudaStream_t stream = raft::resource::get_cuda_stream(res).get();

  int64_t n_pool = 0, dim = 0, nq = 0, qdim = 0;
  auto base_host  = load_fbin(o.base, o.max_rows, &n_pool, &dim);
  auto query_host = load_fbin(o.queries, o.n_queries, &nq, &qdim);
  if (qdim != dim) { throw std::runtime_error("query and base dimensions differ"); }
  if (static_cast<int64_t>(n_pool) > int64_t{0xFFFFFFFE}) {
    throw std::runtime_error("base too large for uint32_t IDs");
  }

  const DistanceType metric =
    o.metric == "ip" ? DistanceType::InnerProduct : DistanceType::L2Expanded;
  bench_data d(res, n_pool, dim, nq, metric);
  RAFT_CUDA_TRY(cudaMemcpyAsync(d.pool_f.data_handle(),
                                base_host.data(),
                                base_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream));
  RAFT_CUDA_TRY(cudaMemcpyAsync(d.queries_f.data_handle(),
                                query_host.data(),
                                query_host.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream));
  to_half(stream, d.pool_f.data_handle(), d.pool_h.data_handle(), n_pool * dim);
  to_half(stream, d.queries_f.data_handle(), d.queries_h.data_handle(), nq * dim);
  RAFT_CUDA_TRY(cudaStreamSynchronize(stream));
  base_host.clear();
  base_host.shrink_to_fit();

  workload w = make_workload(o, n_pool);

  reporter rep(o.out);
  {
    int dev = 0;
    cudaDeviceProp prop{};
    int driver = 0, runtime = 0;
    RAFT_CUDA_TRY(cudaGetDevice(&dev));
    RAFT_CUDA_TRY(cudaGetDeviceProperties(&prop, dev));
    RAFT_CUDA_TRY(cudaDriverGetVersion(&driver));
    RAFT_CUDA_TRY(cudaRuntimeGetVersion(&runtime));
    std::ostringstream ss;
    ss << "gpu=" << prop.name << " sm_" << prop.major << prop.minor << " driver_api=" << driver
       << " runtime=" << runtime;
    rep.comment(ss.str());
    std::ostringstream ws;
    ws << "base=" << o.base << " rows=" << n_pool << " dim=" << dim << " queries=" << nq
       << " metric=" << o.metric << " k=" << o.k << " n_init=" << w.n_init << " cycles=" << o.cycles
       << " insert_frac=" << o.insert_frac << " delete_frac=" << o.delete_frac
       << " delete_order=" << o.delete_order << " jasper_degree=" << o.jasper_degree
       << " jasper_build_beam=" << o.jasper_build_beam << " jasper_passes=" << o.jasper_passes
       << " jasper_consolidate_alpha="
       << (o.jasper_cons_alpha > 0.0f ? o.jasper_cons_alpha : o.jasper_alpha)
       << " cagra_degree=" << o.cagra_degree << " cagra_inter_degree=" << o.cagra_inter_degree;
    rep.comment(ws.str());
  }

  for (const auto& a : o.algos) {
    std::cout << "== " << a << " ==\n";
    if (a == "jasper") {
      run_jasper(res, o, d, w, rep);
    } else if (a == "cagra") {
      run_cagra(res, o, d, w, rep);
    } else if (a == "cagra_rebuild") {
      run_cagra_rebuild(res, o, d, w, rep);
    } else if (a == "tiered") {
      run_tiered(res, o, d, w, rep);
    } else {
      throw std::invalid_argument("unknown algorithm " + a);
    }
  }
}

}  // namespace

int main(int argc, char** argv)
{
  try {
    const options o = parse_options(argc, argv);
    if (o.pool) {
      auto orig = rmm::mr::set_current_device_resource(rmm::mr::pool_memory_resource{
        rmm::mr::get_current_device_resource_ref(), 1024 * 1024 * 1024ull});
      run(o);
      rmm::mr::set_current_device_resource(std::move(orig));
    } else {
      run(o);
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
