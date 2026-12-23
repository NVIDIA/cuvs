/*
 * SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cuvs/core/c_api.h>
#include <cuvs/version_config.h>

#include <raft/core/device_resources_snmg.hpp>
#include <raft/core/memory_tracking_resources.hpp>
#include <raft/core/resource/cuda_stream.hpp>
#include <raft/core/resource/cuda_stream_pool.hpp>
#include <raft/core/resource/device_id.hpp>
#include <raft/core/resource/device_memory_resource.hpp>
#include <raft/core/resource/multi_gpu.hpp>
#include <raft/core/resource/pinned_memory_resource.hpp>
#include <raft/core/resource/resource_types.hpp>
#include <raft/core/resources.hpp>
#include <raft/util/cudart_utils.hpp>
#include <rapids_logger/logger.hpp>
#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream_pool.hpp>
#include <rmm/mr/cuda_async_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/managed_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pinned_host_memory_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

#include <cuda/memory_pool>
#include <cuda/memory_resource>
#include <cuda/stream>

#include "../core/exceptions.hpp"

#include <chrono>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

struct pool_installation {
  bool active{true};
  std::optional<cuda::mr::any_device_resource> previous_resource;
};

using pool_installation_list = std::list<pool_installation>;

struct pool_registry {
  std::mutex mutex;
  std::map<int, pool_installation_list> devices;
};

pool_registry& get_pool_registry()
{
  static pool_registry registry;
  return registry;
}

void check_memory_pool_can_be_set(raft::resources const& res)
{
  RAFT_EXPECTS(
    !res.has_resource_factory(raft::resource::resource_type::WORKSPACE_RESOURCE) &&
      !res.has_resource_factory(raft::resource::resource_type::LARGE_WORKSPACE_RESOURCE),
    "memory pool must be set before workspace resources are configured or used");
}

class single_gpu_resources : public raft::resources {
 public:
  ~single_gpu_resources() override { reset_memory_pool(); }

  void set_memory_pool(int percent_of_free_memory)
  {
    RAFT_EXPECTS(percent_of_free_memory > 0 && percent_of_free_memory <= 100,
                 "percent_of_free_memory must be in the range [1, 100]");
    check_memory_pool_can_be_set(*this);

    reset_memory_pool();
    auto& registry = get_pool_registry();
    std::lock_guard<std::mutex> lock{registry.mutex};
    auto device_id = rmm::get_current_cuda_device();
    auto pool      = rmm::mr::pool_memory_resource{
      rmm::mr::get_current_device_resource_ref(),
      rmm::percent_of_free_device_memory(percent_of_free_memory)};
    auto& installations = registry.devices[device_id.value()];
    auto installation   = installations.emplace(installations.end());
    try {
      installation->previous_resource.emplace(
        rmm::mr::set_per_device_resource(device_id, std::move(pool)));
    } catch (...) {
      installations.erase(installation);
      if (installations.empty()) { registry.devices.erase(device_id.value()); }
      throw;
    }
    pool_device_id_     = device_id;
    pool_installation_ = installation;
  }

 private:
  void reset_memory_pool()
  {
    if (!pool_device_id_.has_value()) { return; }

    auto& registry = get_pool_registry();
    std::lock_guard<std::mutex> lock{registry.mutex};
    rmm::cuda_set_device_raii device_guard{*pool_device_id_};
    auto& installations = registry.devices.at(pool_device_id_->value());
    pool_installation_->active = false;

    // Newer pools may still use an older pool as their upstream resource. Leave the
    // older pool in the chain until all pools above it have been removed.
    while (!installations.empty() && !installations.back().active) {
      auto previous = std::move(*installations.back().previous_resource);
      installations.pop_back();
      rmm::mr::set_per_device_resource(*pool_device_id_, std::move(previous));
    }
    if (installations.empty()) { registry.devices.erase(pool_device_id_->value()); }
    pool_device_id_.reset();
  }

  std::optional<rmm::cuda_device_id> pool_device_id_;
  pool_installation_list::iterator pool_installation_;
};

}  // namespace

extern "C" cuvsError_t cuvsResourcesCreate(cuvsResources_t* res)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = new single_gpu_resources{};
    *res         = reinterpret_cast<uintptr_t>(res_ptr);
  });
}

extern "C" cuvsError_t cuvsResourcesSetMemoryPool(cuvsResources_t res,
                                                   int percent_of_free_memory)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = dynamic_cast<single_gpu_resources*>(reinterpret_cast<raft::resources*>(res));
    RAFT_EXPECTS(res_ptr != nullptr,
                 "memory pools are not supported on memory-tracking resources");
    res_ptr->set_memory_pool(percent_of_free_memory);
  });
}

extern "C" cuvsError_t cuvsResourcesSetStreamPool(cuvsResources_t res, size_t num_streams)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(num_streams > 0, "num_streams must be greater than zero");
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    RAFT_EXPECTS(res_ptr != nullptr, "res must not be NULL");
    raft::resource::set_cuda_stream_pool(
      *res_ptr, std::make_shared<rmm::cuda_stream_pool>(num_streams));
  });
}

extern "C" cuvsError_t cuvsResourcesSetWorkspacePool(cuvsResources_t res, size_t initial_size_bytes)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    // Create an uncapped pool: pre-warms with initial_size_bytes to avoid cudaMalloc on every
    // query, but can grow beyond that if an allocation exceeds the initial reservation.
    raft::resource::set_workspace_resource(
      *res_ptr,
      rmm::mr::pool_memory_resource{rmm::mr::get_current_device_resource_ref(),
                                    initial_size_bytes});
  });
}

extern "C" cuvsError_t cuvsResourcesCreateWithMemoryTracking(cuvsResources_t* res,
                                                             const char* csv_path,
                                                             int64_t sample_interval_ms)
{
  return cuvs::core::translate_exceptions([=] {
    if (csv_path == nullptr || csv_path[0] == '\0') {
      throw std::invalid_argument("csv_path must be a non-empty string");
    }
    if (sample_interval_ms < 0) {
      throw std::invalid_argument("sample_interval_ms must be >= 0");
    }
    auto res_ptr = new raft::memory_tracking_resources{
      std::string{csv_path}, std::chrono::milliseconds{sample_interval_ms}};
    *res = reinterpret_cast<uintptr_t>(res_ptr);
  });
}

extern "C" cuvsError_t cuvsResourcesDestroy(cuvsResources_t res)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    delete res_ptr;
  });
}

extern "C" cuvsError_t cuvsMultiGpuResourcesCreate(cuvsResources_t* res)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = new raft::device_resources_snmg{};
    *res         = reinterpret_cast<uintptr_t>(res_ptr);
  });
}

extern "C" cuvsError_t cuvsMultiGpuResourcesCreateWithDeviceIds(cuvsResources_t* res,
                                                                DLManagedTensor* device_ids)
{
  return cuvs::core::translate_exceptions([=] {
    // Basic validation
    if (device_ids == nullptr || device_ids->dl_tensor.data == nullptr) {
      throw std::invalid_argument("device_ids cannot be null");
    }

    // Check data type is int32
    if (device_ids->dl_tensor.dtype.code != kDLInt || device_ids->dl_tensor.dtype.bits != 32) {
      throw std::invalid_argument("device_ids must be int32");
    }

    // Check data is on host
    if (device_ids->dl_tensor.device.device_type != kDLCPU) {
      throw std::invalid_argument("device_ids must be on host memory");
    }

    // Cast void* to int* to perform pointer arithmetic
    int* data_ptr = static_cast<int*>(device_ids->dl_tensor.data);
    std::vector<int> ids(data_ptr, data_ptr + device_ids->dl_tensor.shape[0]);

    auto res_ptr = new raft::device_resources_snmg{ids};
    *res         = reinterpret_cast<uintptr_t>(res_ptr);
  });
}

extern "C" cuvsError_t cuvsMultiGpuResourcesDestroy(cuvsResources_t res)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::device_resources_snmg*>(res);
    delete res_ptr;
  });
}

extern "C" cuvsError_t cuvsMultiGpuResourcesSetMemoryPool(cuvsResources_t res,
                                                          int percent_of_free_memory)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::device_resources_snmg*>(res);
    RAFT_EXPECTS(res_ptr != nullptr, "res must not be NULL");
    check_memory_pool_can_be_set(*res_ptr);
    for (auto const& device_res : raft::resource::get_multi_gpu_resource(*res_ptr)) {
      check_memory_pool_can_be_set(device_res);
    }
    res_ptr->set_memory_pool(percent_of_free_memory);
  });
}

extern "C" cuvsError_t cuvsMultiGpuResourcesSetStreamPool(cuvsResources_t res,
                                                          size_t num_streams)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::device_resources_snmg*>(res);
    RAFT_EXPECTS(res_ptr != nullptr, "res must not be NULL");
    res_ptr->set_stream_pool(num_streams);
  });
}

extern "C" cuvsError_t cuvsStreamSet(cuvsResources_t res, cudaStream_t stream)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    raft::resource::set_cuda_stream(*res_ptr, static_cast<cuda::stream_ref>(stream));
  });
}

extern "C" cuvsError_t cuvsStreamGet(cuvsResources_t res, cudaStream_t* stream)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    *stream      = raft::resource::get_cuda_stream(*res_ptr).get();
  });
}

extern "C" cuvsError_t cuvsStreamSync(cuvsResources_t res)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    raft::resource::sync_stream(*res_ptr);
  });
}

extern "C" cuvsError_t cuvsDeviceIdGet(cuvsResources_t res, int* device_id)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    *device_id   = raft::resource::get_device_id(*res_ptr);
  });
}

extern "C" cuvsError_t cuvsRMMAlloc(cuvsResources_t res, void** ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    auto stream  = raft::resource::get_cuda_stream(*res_ptr);
    *ptr         = raft::resource::get_workspace_resource_ref(*res_ptr).allocate(stream, bytes);
  });
}

extern "C" cuvsError_t cuvsRMMFree(cuvsResources_t res, void* ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] {
    auto res_ptr = reinterpret_cast<raft::resources*>(res);
    auto stream  = raft::resource::get_cuda_stream(*res_ptr);
    raft::resource::get_workspace_resource_ref(*res_ptr).deallocate(stream, ptr, bytes);
  });
}

extern "C" cuvsError_t cuvsRMMPoolMemoryResourceEnable(int initial_pool_size_percent,
                                                       int max_pool_size_percent,
                                                       bool managed)
{
  return cuvs::core::translate_exceptions([=] {
    auto initial_size = rmm::percent_of_free_device_memory(initial_pool_size_percent);
    auto max_size     = rmm::percent_of_free_device_memory(max_pool_size_percent);

    if (managed) {
      rmm::mr::set_current_device_resource(
        rmm::mr::pool_memory_resource{rmm::mr::managed_memory_resource{}, initial_size, max_size});
    } else {
      rmm::mr::set_current_device_resource(
        rmm::mr::pool_memory_resource{rmm::mr::cuda_memory_resource{}, initial_size, max_size});
    }
  });
}

extern "C" cuvsError_t cuvsRMMAsyncMemoryResourceEnable()
{
  return cuvs::core::translate_exceptions([=] {
    rmm::mr::set_current_device_resource(rmm::mr::cuda_async_memory_resource{});
  });
}

extern "C" cuvsError_t cuvsRMMMemoryResourceReset()
{
  return cuvs::core::translate_exceptions([=] {
    rmm::mr::reset_current_device_resource();
  });
}

namespace {
// One process-wide resource: pinned_host_memory_resource is stateless, so a buffer allocated on
// one thread can be freed on another (a thread_local resource left it null on other threads).
rmm::mr::pinned_host_memory_resource& pinned_mr()
{
  static rmm::mr::pinned_host_memory_resource mr;
  return mr;
}

// Owns one cuda::shared_pinned_memory_pool. Copies share the underlying cudaMemPool_t.
struct pinned_memory_pool_handle {
  cuda::shared_pinned_memory_pool pool;
};

pinned_memory_pool_handle* pinned_pool_from_handle(cuvsPinnedMemoryPool_t pool)
{
  auto* handle = reinterpret_cast<pinned_memory_pool_handle*>(pool);
  RAFT_EXPECTS(handle != nullptr, "pool must not be NULL");
  return handle;
}

cuda::shared_pinned_memory_pool make_shared_pinned_pool(size_t initial_pool_size_bytes,
                                                        size_t max_pool_size_bytes)
{
  RAFT_EXPECTS(max_pool_size_bytes > 0 && max_pool_size_bytes >= initial_pool_size_bytes,
               "max_pool_size_bytes must be positive and at least initial_pool_size_bytes");
  cuda::memory_pool_properties props{};
  props.initial_pool_size = initial_pool_size_bytes;
  props.max_pool_size     = max_pool_size_bytes;
#if _CCCL_CTK_AT_LEAST(13, 0)
  return cuda::shared_pinned_memory_pool{props};
#else
  // CTK 12.9 has no host-location constructor. CCCL's own default pool uses NUMA node 0.
  return cuda::shared_pinned_memory_pool{0, props};
#endif
}

raft::resources* resources_from_handle(cuvsResources_t res)
{
  auto* res_ptr = reinterpret_cast<raft::resources*>(res);
  RAFT_EXPECTS(res_ptr != nullptr, "res must not be NULL");
  return res_ptr;
}
}  // namespace

extern "C" cuvsError_t cuvsPinnedMemoryPoolCreate(cuvsPinnedMemoryPool_t* pool,
                                                  size_t initial_pool_size_bytes,
                                                  size_t max_pool_size_bytes)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(pool != nullptr, "pool must not be NULL");
    auto* handle = new pinned_memory_pool_handle{
      make_shared_pinned_pool(initial_pool_size_bytes, max_pool_size_bytes)};
    *pool = reinterpret_cast<uintptr_t>(handle);
  });
}

extern "C" cuvsError_t cuvsPinnedMemoryPoolDestroy(cuvsPinnedMemoryPool_t pool)
{
  return cuvs::core::translate_exceptions([=] { delete pinned_pool_from_handle(pool); });
}

extern "C" cuvsError_t cuvsPinnedMemoryPoolAlloc(cuvsPinnedMemoryPool_t pool, void** ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(ptr != nullptr, "ptr must not be NULL");
    *ptr = pinned_pool_from_handle(pool)->pool.allocate_sync(bytes);
  });
}

extern "C" cuvsError_t cuvsPinnedMemoryPoolFree(cuvsPinnedMemoryPool_t pool, void* ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions(
    [=] { pinned_pool_from_handle(pool)->pool.deallocate_sync(ptr, bytes); });
}

extern "C" cuvsError_t cuvsResourcesSetPinnedMemoryPool(cuvsResources_t res, cuvsPinnedMemoryPool_t pool)
{
  return cuvs::core::translate_exceptions([=] {
    raft::resource::set_pinned_memory_resource(*resources_from_handle(res),
                                               pinned_pool_from_handle(pool)->pool);
  });
}

extern "C" cuvsError_t cuvsResourcesPinnedAlloc(cuvsResources_t res, void** ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(ptr != nullptr, "ptr must not be NULL");
    auto mr = raft::resource::get_pinned_memory_resource_ref(*resources_from_handle(res));
    *ptr    = mr.allocate_sync(bytes, cuda::mr::default_cuda_malloc_alignment);
  });
}

extern "C" cuvsError_t cuvsResourcesPinnedFree(cuvsResources_t res, void* ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] {
    auto mr = raft::resource::get_pinned_memory_resource_ref(*resources_from_handle(res));
    mr.deallocate_sync(ptr, bytes, cuda::mr::default_cuda_malloc_alignment);
  });
}

extern "C" cuvsError_t cuvsRMMHostAlloc(void** ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] { *ptr = pinned_mr().allocate_sync(bytes); });
}

extern "C" cuvsError_t cuvsRMMHostFree(void* ptr, size_t bytes)
{
  return cuvs::core::translate_exceptions([=] { pinned_mr().deallocate_sync(ptr, bytes); });
}

thread_local std::string last_error_text = "";

extern "C" const char* cuvsGetLastErrorText()
{
  return last_error_text.empty() ? NULL : last_error_text.c_str();
}

extern "C" void cuvsSetLogLevel(cuvsLogLevel_t verbosity)
{
  rapids_logger::level_enum level = rapids_logger::level_enum::trace;
  switch (verbosity) {
    case CUVS_LOG_LEVEL_TRACE:
      level = rapids_logger::level_enum::trace;
      break;
    case CUVS_LOG_LEVEL_DEBUG:
      level = rapids_logger::level_enum::debug;
      break;
    case CUVS_LOG_LEVEL_INFO:
      level = rapids_logger::level_enum::info;
      break;
    case CUVS_LOG_LEVEL_WARN:
      level = rapids_logger::level_enum::warn;
      break;
    case CUVS_LOG_LEVEL_ERROR:
      level = rapids_logger::level_enum::error;
      break;
    case CUVS_LOG_LEVEL_CRITICAL:
      level = rapids_logger::level_enum::critical;
      break;
    case CUVS_LOG_LEVEL_OFF:
      level = rapids_logger::level_enum::off;
      break;
    default: RAFT_FAIL("Unsupported cuvsLogLevel_t value provided");
  }
  raft::default_logger().set_level(level);
}

extern "C" cuvsLogLevel_t cuvsGetLogLevel()
{
  return static_cast<cuvsLogLevel_t>(raft::default_logger().level());
}

extern "C" void cuvsSetLastErrorText(const char* error) { last_error_text = error ? error : ""; }

extern "C" cuvsError_t cuvsVersionGet(uint16_t* major, uint16_t* minor, uint16_t* patch)
{
  *major = CUVS_VERSION_MAJOR;
  *minor = CUVS_VERSION_MINOR;
  *patch = CUVS_VERSION_PATCH;
  return CUVS_SUCCESS;
}

namespace {
template <typename T>
void _copy_matrix(cuvsResources_t res, DLManagedTensor* src_managed, DLManagedTensor* dst_managed)
{
  DLTensor& src = src_managed->dl_tensor;
  DLTensor& dst = dst_managed->dl_tensor;
  auto res_ptr  = reinterpret_cast<raft::resources*>(res);
  auto stream   = raft::resource::get_cuda_stream(*res_ptr);

  if (src.ndim == 2) {
    // use raft::copy_matrix for 2D tensors - this will handle copying from strided to non-strided
    // views well
    int64_t src_row_stride = src.strides == nullptr ? src.shape[1] : src.strides[0];
    int64_t dst_row_stride = dst.strides == nullptr ? dst.shape[1] : dst.strides[0];

    raft::copy_matrix<T>(static_cast<T*>(dst.data),
                         dst_row_stride,
                         static_cast<const T*>(src.data),
                         src_row_stride,
                         src.shape[1],
                         src.shape[0],
                         stream);
  } else {
    // Otherwise use cudaMemcpyAsync - and assert that we don't have strided data
    RAFT_EXPECTS(src.strides == nullptr, "cuvsCopyMatrix only supports strides with 2D inputs");
    RAFT_EXPECTS(dst.strides == nullptr, "cuvsCopyMatrix only supports strides with 2D inputs");

    size_t elements = 1;
    for (int64_t i = 0; i < src.ndim; ++i) {
      elements *= src.shape[i];
    }
    raft::copy<T>(static_cast<T*>(dst.data), static_cast<const T*>(src.data), elements, stream);
  }
}
}  // namespace

extern "C" cuvsError_t cuvsMatrixCopy(cuvsResources_t res,
                                      DLManagedTensor* src_managed,
                                      DLManagedTensor* dst_managed)
{
  return cuvs::core::translate_exceptions([=] {
    DLTensor& src = src_managed->dl_tensor;
    DLTensor& dst = dst_managed->dl_tensor;

    RAFT_EXPECTS(src.ndim == dst.ndim, "src and dst tensors should have the same dimensions");

    for (int64_t i = 0; i < src.ndim; ++i) {
      RAFT_EXPECTS(src.shape[i] == dst.shape[i], "shape mismatch between src and dst tensors");
    }
    RAFT_EXPECTS(src.dtype.code == dst.dtype.code, "dtype mismatch between src and dst tensors");

    // at some point we could probably copy from a float32 to a float16 here, but for the
    // moment this isn't supported
    RAFT_EXPECTS(src.dtype.bits == dst.dtype.bits,
                 "dtype bits width mismatch between src and dst tensors");

    if (src.dtype.code == kDLFloat && src.dtype.bits == 32) {
      _copy_matrix<float>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLFloat && src.dtype.bits == 16) {
      _copy_matrix<half>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLFloat && src.dtype.bits == 64) {
      _copy_matrix<double>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLInt && src.dtype.bits == 8) {
      _copy_matrix<int8_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLInt && src.dtype.bits == 16) {
      _copy_matrix<int16_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLInt && src.dtype.bits == 32) {
      _copy_matrix<int32_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLInt && src.dtype.bits == 64) {
      _copy_matrix<int64_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLUInt && src.dtype.bits == 8) {
      _copy_matrix<uint8_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLUInt && src.dtype.bits == 16) {
      _copy_matrix<uint16_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLUInt && src.dtype.bits == 32) {
      _copy_matrix<uint32_t>(res, src_managed, dst_managed);
    } else if (src.dtype.code == kDLUInt && src.dtype.bits == 64) {
      _copy_matrix<uint64_t>(res, src_managed, dst_managed);
    } else {
      RAFT_FAIL("Unsupported dtype: %d and bits: %d", src.dtype.code, src.dtype.bits);
    }
  });
}

extern "C" void cuvsMatrixDestroy(DLManagedTensor* tensor)
{
  if (tensor->dl_tensor.shape != nullptr) {
    delete[] tensor->dl_tensor.shape;
    tensor->dl_tensor.shape = nullptr;
  }
  if (tensor->dl_tensor.strides != nullptr) {
    delete[] tensor->dl_tensor.strides;
    tensor->dl_tensor.strides = nullptr;
  }
}

extern "C" cuvsError_t cuvsMatrixSliceRows(cuvsResources_t res,
                                           DLManagedTensor* src_managed,
                                           int64_t start,
                                           int64_t end,
                                           DLManagedTensor* dst_managed)
{
  return cuvs::core::translate_exceptions([=] {
    RAFT_EXPECTS(end >= start, "end index must be greater than start index");

    DLTensor& src = src_managed->dl_tensor;
    DLTensor& dst = dst_managed->dl_tensor;
    RAFT_EXPECTS(src.ndim <= 2, "src should be a 1 or 2 dimensional tensor");
    RAFT_EXPECTS(src.shape != nullptr, "shape should be initialized in the src tensor");

    dst.dtype    = src.dtype;
    dst.device   = src.device;
    dst.ndim     = src.ndim;
    dst.shape    = new int64_t[dst.ndim];
    dst.shape[0] = end - start;

    int64_t row_strides = 1;

    if (dst.ndim == 2) {
      dst.shape[1] = src.shape[1];
      row_strides = dst.shape[1];

      if (src.strides) {
        dst.strides = new int64_t[2];
        row_strides = dst.strides[0] = src.strides[0];
        dst.strides[1]               = src.strides[1];
      }
    }

    dst.data = static_cast<char*>(src.data) + start * row_strides * (dst.dtype.bits / 8);
    dst_managed->deleter = cuvsMatrixDestroy;
  });
}
