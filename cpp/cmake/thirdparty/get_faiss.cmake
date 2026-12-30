#=============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
#=============================================================================

function(find_and_configure_faiss)
  option(CUVS_CPU_ONLY_FAISS_ENABLE_SVE "Enable SVE support for CPU ONLY FAISS" OFF)
  set(oneValueArgs VERSION REPOSITORY PINNED_TAG BUILD_STATIC_LIBS EXCLUDE_FROM_ALL ENABLE_GPU)
  cmake_parse_arguments(PKG "${options}" "${oneValueArgs}"
                        "${multiValueArgs}" ${ARGN} )

  rapids_find_generate_module(faiss
    HEADER_NAMES  faiss/IndexFlat.h
    LIBRARY_NAMES faiss
    )

  set(patch_dir "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../patches")
  include("${rapids-cmake-dir}/cpm/package_override.cmake")
  rapids_cpm_package_override("${patch_dir}/faiss_override.json")

  include("${rapids-cmake-dir}/cpm/detail/package_info.cmake")
  rapids_cpm_package_info(faiss
    VERSION_VAR version
    FIND_VAR find_args
    CPM_VAR cpm_args
  )

  set(CPM_DOWNLOAD_faiss ON)
  set(BUILD_SHARED_LIBS ON)
  if (PKG_BUILD_STATIC_LIBS)
    set(BUILD_SHARED_LIBS OFF)
  endif()

  include(${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../modules/FindAVX.cmake)
  include(${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../modules/FindSVE.cmake)
  # Link against AVX CPU lib if it exists
  set(CUVS_FAISS_OPT_LEVEL "generic")
  if(CXX_AVX2_FOUND)
    set(CUVS_FAISS_OPT_LEVEL "avx2")
  endif()
  if(CXX_SVE_FOUND AND CUVS_CPU_ONLY_FAISS_ENABLE_SVE)
    set(CUVS_FAISS_OPT_LEVEL "sve")
  endif()

  rapids_cpm_find(faiss ${version} ${build_patch_only}
    GLOBAL_TARGETS faiss faiss_avx2 faiss_sve faiss_gpu_objs faiss::faiss faiss::faiss_avx2 faiss::faiss_sve
    CPM_ARGS
    GIT_REPOSITORY ${repository}
    GIT_TAG ${tag}
    GIT_SHALLOW ${shallow} ${patch_command}
    EXCLUDE_FROM_ALL ${exclude}
    OPTIONS
    "BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS}"
    "FAISS_ENABLE_GPU ${PKG_ENABLE_GPU}"
    "FAISS_ENABLE_CUVS ${PKG_ENABLE_GPU}"
    "FAISS_ENABLE_PYTHON OFF"
    "FAISS_OPT_LEVEL ${CUVS_FAISS_OPT_LEVEL}"
    "FAISS_USE_CUDA_TOOLKIT_STATIC ON"
    "BUILD_TESTING OFF"
    "CMAKE_MESSAGE_LOG_LEVEL VERBOSE"
    )

  include("${rapids-cmake-dir}/cpm/detail/display_patch_status.cmake")
  rapids_cpm_display_patch_status(faiss)

  if(TARGET faiss AND NOT TARGET faiss::faiss)
    add_library(faiss::faiss ALIAS faiss)
    # We need to ensure that faiss has all the conda information. So we use this approach so that
    # faiss will have the conda includes/link dirs
    target_link_libraries(faiss PRIVATE $<TARGET_NAME_IF_EXISTS:conda_env>)
  endif()
  if(TARGET faiss_avx2 AND NOT TARGET faiss::faiss_avx2)
    add_library(faiss::faiss_avx2 ALIAS faiss_avx2)
    # We need to ensure that faiss has all the conda information. So we use this approach so that
    # faiss will have the conda includes/link dirs
    target_link_libraries(faiss_avx2 PRIVATE $<TARGET_NAME_IF_EXISTS:conda_env>)
  endif()
  if(TARGET faiss_sve AND NOT TARGET faiss::faiss_sve)
    add_library(faiss::faiss_sve ALIAS faiss_sve)
    # We need to ensure that faiss has all the conda information. So we use this approach so that
    # faiss will have the conda includes/link dirs
    target_link_libraries(faiss_sve PRIVATE $<TARGET_NAME_IF_EXISTS:conda_env>)
  endif()
  if(TARGET faiss_gpu_objs AND NOT TARGET faiss::faiss_gpu_objs)
    add_library(faiss::faiss_gpu_objs ALIAS faiss_gpu_objs)
    # We need to ensure that faiss has all the conda information. So we use this approach so that
    # faiss will have the conda includes/link dirs
    target_link_libraries(faiss_gpu_objs PRIVATE $<TARGET_NAME_IF_EXISTS:conda_env>)
  endif()

  if(TARGET faiss_gpu_objs)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
      target_compile_options(faiss_gpu_objs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--compress-mode=size>)
      list(LENGTH CMAKE_CUDA_ARCHITECTURES _cuvs_faiss_num_cuda_archs)
      if(_cuvs_faiss_num_cuda_archs GREATER 1)
        target_compile_options(faiss_gpu_objs PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=--concat>)
      endif()
    endif()
    # Match cuVS's static cudart linking so a shared libfaiss*.so does not gain a dynamic
    # libcudart.so dependency while keeping libcublas dynamic.
    if(TARGET CUDA::cudart_static)
      foreach(_prop LINK_LIBRARIES INTERFACE_LINK_LIBRARIES)
        get_target_property(_libs faiss_gpu_objs ${_prop})
        if(_libs)
          list(TRANSFORM _libs REPLACE "CUDA::cudart($|>)" "CUDA::cudart_static\\1")
          set_target_properties(faiss_gpu_objs PROPERTIES ${_prop} "${_libs}")
        endif()
      endforeach()
    endif()
  endif()

  if(faiss_ADDED)
    rapids_export(BUILD faiss
                  EXPORT_SET faiss-targets
                  GLOBAL_TARGETS ${CUVS_FAISS_EXPORT_GLOBAL_TARGETS}
                  NAMESPACE faiss::)
  endif()

  # We don't look at the existence of `faiss_avx2` as it will always exist
  # even when CXX_AVX2_FOUND is false. In addition for arm builds the
  # faiss_avx2 is marked as `EXCLUDE_FROM_ALL` so we don't want to add
  # a dependency to it. Adding a dependency will cause it to compile,
  # and fail due to invalid compiler flags.
  if(CXX_AVX2_FOUND)
    set(_cuvs_faiss_target faiss_avx2)
  elseif(CXX_SVE_FOUND AND CUVS_CPU_ONLY_FAISS_ENABLE_SVE)
    set(_cuvs_faiss_target faiss_sve)
  else()
    set(_cuvs_faiss_target faiss)
  endif()

  set(CUVS_FAISS_TARGET "${_cuvs_faiss_target}" PARENT_SCOPE)
  set(CUVS_FAISS_CPU_TARGETS "faiss::${_cuvs_faiss_target}" PARENT_SCOPE)

  # Need to tell CMake to rescan the link group of faiss::faiss_gpu_objs and faiss
  # so that we get proper link order when they are static.
  if(PKG_ENABLE_GPU AND PKG_BUILD_STATIC_LIBS)
    set(_cuvs_faiss_gpu_targets
        "$<LINK_GROUP:RESCAN,$<LINK_LIBRARY:WHOLE_ARCHIVE,faiss_gpu_objs>,faiss::${_cuvs_faiss_target}>"
    )
  else()
    set(_cuvs_faiss_gpu_targets "faiss::${_cuvs_faiss_target}")
  endif()

  set(CUVS_FAISS_GPU_TARGETS "${_cuvs_faiss_gpu_targets}" PARENT_SCOPE)
  set(CUVS_FAISS_TARGETS "${_cuvs_faiss_gpu_targets}" PARENT_SCOPE)

endfunction()

find_and_configure_faiss(
  BUILD_STATIC_LIBS ${CUVS_USE_FAISS_STATIC}
  ENABLE_GPU ${CUVS_FAISS_ENABLE_GPU}
)
