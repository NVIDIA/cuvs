# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# ##################################################################################################
# enable testing ################################################################################
# ##################################################################################################

include(rapids-test)

if(PROJECT_IS_TOP_LEVEL)
  rapids_test_init()
endif()

rapids_cmake_install_lib_dir(lib_dir)
include(GNUInstallDirs)

include(${rapids-cmake-dir}/cpm/gtest.cmake)
rapids_cpm_gtest(BUILD_STATIC)

function(ConfigureTest)

  set(options)
  set(oneValueArgs NAME GPUS PERCENT)
  set(multiValueArgs PATH ADDITIONAL_DEP)

  cmake_parse_arguments(_CUVS_TEST "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
  if(NOT DEFINED _CUVS_TEST_GPUS AND NOT DEFINED _CUVS_TEST_PERCENT)
    set(_CUVS_TEST_GPUS 1)
    set(_CUVS_TEST_PERCENT 30)
  endif()
  if(NOT DEFINED _CUVS_TEST_GPUS)
    set(_CUVS_TEST_GPUS 1)
  endif()
  if(NOT DEFINED _CUVS_TEST_PERCENT)
    set(_CUVS_TEST_PERCENT 100)
  endif()

  set(TEST_NAME ${_CUVS_TEST_NAME})

  add_executable(${TEST_NAME} ${_CUVS_TEST_PATH})
  target_link_libraries(
    ${TEST_NAME}
    PRIVATE cuvs::c_api
            GTest::gtest
            GTest::gtest_main
            CUDA::cudart_static
            ${CMAKE_DL_LIBS}
            CUDA::cudart_static
            $<IF:$<BOOL:${CUVSC_STATIC_CUVS_LIBRARY}>,$<COMPILE_ONLY:cuvs::cuvs_static>,cuvs::cuvs>
            $<TARGET_NAME_IF_EXISTS:conda_env>
            ${_CUVS_TEST_ADDITIONAL_DEP}
  )
  set_target_properties(
    ${TEST_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${CUVS_C_BINARY_DIR}/gtests>"
               INSTALL_RPATH "\$ORIGIN/../../../${lib_dir}"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
  )

  target_include_directories(
    ${TEST_NAME} PRIVATE "$<BUILD_INTERFACE:${CUVS_C_SOURCE_DIR}/tests>"
                         "$<BUILD_INTERFACE:${CUVS_C_SOURCE_DIR}/../cpp/tests>"
  )

  rapids_test_add(
    NAME ${TEST_NAME}
    COMMAND ${TEST_NAME}
    GPUS ${_CUVS_TEST_GPUS}
    PERCENT ${_CUVS_TEST_PERCENT}
    INSTALL_COMPONENT_SET testing
  )
endfunction()

add_library(cuvs_c_test_helpers OBJECT c_test_helpers.cu)
target_link_libraries(
  cuvs_c_test_helpers
  PRIVATE cuvs::c_api
          $<IF:$<BOOL:${CUVSC_STATIC_CUVS_LIBRARY}>,$<COMPILE_ONLY:cuvs::cuvs_static>,cuvs::cuvs>
          $<TARGET_NAME_IF_EXISTS:conda_env>
)
set_target_properties(
  cuvs_c_test_helpers
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
target_include_directories(
  cuvs_c_test_helpers PRIVATE "$<BUILD_INTERFACE:${CUVS_C_SOURCE_DIR}/tests>"
                              "$<BUILD_INTERFACE:${CUVS_C_SOURCE_DIR}/../cpp/tests>"
)

ConfigureTest(NAME INTEROP_TEST PATH core/interop.cpp)
ConfigureTest(NAME DATASET_C_TEST PATH core/dataset_c.cpp)
ConfigureTest(
  NAME DISTANCE_C_TEST
  PATH distance/run_pairwise_distance_c.c distance/pairwise_distance_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(NAME KMEANS_C_TEST PATH cluster/kmeans_c.cpp)
ConfigureTest(NAME SELECT_K_C_TEST PATH selection/select_k_c.cpp)
if(BUILD_MG_ALGOS)
  ConfigureTest(NAME KMEANS_MG_C_TEST PATH cluster/kmeans_mg_c.cpp)
endif()
ConfigureTest(
  NAME BRUTEFORCE_C_TEST
  PATH neighbors/run_brute_force_c.c neighbors/brute_force_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME IVF_FLAT_C_TEST
  PATH neighbors/run_ivf_flat_c.c neighbors/ann_ivf_flat_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME IVF_PQ_C_TEST
  PATH neighbors/run_ivf_pq_c.c neighbors/ann_ivf_pq_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME IVF_SQ_C_TEST
  PATH neighbors/run_ivf_sq_c.c neighbors/ann_ivf_sq_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME CAGRA_C_TEST
  PATH neighbors/ann_cagra_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME MG_C_TEST
  PATH neighbors/run_mg_c.c neighbors/ann_mg_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME ALL_NEIGHBORS_C_TEST
  PATH neighbors/run_all_neighbors_c.c neighbors/all_neighbors_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)

ConfigureTest(
  NAME PCA_C_TEST
  PATH preprocessing/pca_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)
ConfigureTest(
  NAME RABITQ_C_TEST
  PATH preprocessing/rabitq_c.cpp
  ADDITIONAL_DEP cuvs_c_test_helpers
)

if(BUILD_CAGRA_HNSWLIB)
  ConfigureTest(NAME HNSW_C_TEST PATH neighbors/ann_hnsw_c.cpp)
  target_link_libraries(HNSW_C_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(HNSW_C_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB)
endif()

# ##################################################################################################
# * Validate C API ---------------------------------------------------------------

ConfigureTest(NAME cuvs_c_headers PATH core/headers.c)
ConfigureTest(NAME cuvs_c_test PATH core/c_api.c)
ConfigureTest(NAME cuvs_c_resource_pool_test PATH core/resource_pool.cpp)
ConfigureTest(NAME cuvs_c_resource_stream_pool_test PATH core/resource_stream_pool.cpp)
ConfigureTest(NAME cuvs_c_host_alloc_test PATH core/host_alloc.cpp)
ConfigureTest(NAME cuvs_c_neighbors_test PATH neighbors/c_api.c)

# ##################################################################################################
# * Validate installed headers are listed in `all.h`

include(cmake/header_check.cmake)
cuvs_c_add_header_check("${CUVS_C_SOURCE_DIR}" "cuvs/core/all.h" INSTALL_COMPONENT_SET testing)

# ##################################################################################################
# * Install Tests ---------------------------------------------------------------

if(PROJECT_IS_TOP_LEVEL)
  rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/gtests/libcuvs)
endif()
