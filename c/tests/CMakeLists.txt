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

# Declares the tests that are listed in a JSON file. The JSON file is the source of truth for the
# test names and the sources of each test:
#
# { "tests": { "<NAME>": { "srcs": ["<source>", ...] }, ... } }
#
# Options that are specific to a test are set after the declaration, in the "test options" section.
function(AddJSONTests)
  set(options)
  set(oneValueArgs FILE)
  set(multiValueArgs)
  cmake_parse_arguments(_CUVS_JSON "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  if(NOT DEFINED _CUVS_JSON_FILE)
    message(FATAL_ERROR "AddJSONTests requires FILE")
  endif()

  cmake_path(ABSOLUTE_PATH _CUVS_JSON_FILE BASE_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
  rapids_json_parse(_cuvs_json FILE "${_CUVS_JSON_FILE}" OBJECTS tests)
  string(JSON _cuvs_json_len LENGTH "${_cuvs_json_tests}")
  if(_cuvs_json_len EQUAL 0)
    return()
  endif()
  math(EXPR _cuvs_json_last "${_cuvs_json_len} - 1")

  # cmake-lint: disable=E1120
  foreach(_idx RANGE 0 ${_cuvs_json_last})
    string(JSON _test_name MEMBER "${_cuvs_json_tests}" ${_idx})
    rapids_json_parse(_cuvs_json_test STRING "${_cuvs_json_tests}" KEY ${_test_name} LISTS srcs)
    if(NOT DEFINED _cuvs_json_test_srcs)
      message(FATAL_ERROR "${_CUVS_JSON_FILE}: test '${_test_name}' must have srcs")
    endif()

    add_executable(${_test_name} ${_cuvs_json_test_srcs})
    target_link_libraries(
      ${_test_name}
      PRIVATE cuvs::c_api
              GTest::gtest
              GTest::gtest_main
              $<IF:$<BOOL:${CUVSC_STATIC_CUVS_LIBRARY}>,$<COMPILE_ONLY:cuvs::cuvs_static>,cuvs::cuvs>
              $<TARGET_NAME_IF_EXISTS:conda_env>
    )
    set_target_properties(
      ${_test_name}
      PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${CUVS_C_BINARY_DIR}/gtests>"
                 INSTALL_RPATH "\$ORIGIN/../../../${lib_dir}"
                 CXX_STANDARD 20
                 CXX_STANDARD_REQUIRED ON
                 CUDA_STANDARD 20
                 CUDA_STANDARD_REQUIRED ON
    )

    target_include_directories(
      ${_test_name} PRIVATE "$<BUILD_INTERFACE:${CUVS_C_SOURCE_DIR}/tests>"
                            "$<BUILD_INTERFACE:${CUVS_C_SOURCE_DIR}/../cpp/tests>"
    )

    # The default GPU reservation. Use rapids_test_gpu_requirements to override it.
    rapids_test_add(
      NAME ${_test_name}
      COMMAND ${_test_name}
      GPUS 1
      PERCENT 30
      INSTALL_COMPONENT_SET testing
    )
  endforeach()
endfunction()

# ##################################################################################################
# * test sources ----------------------------------------------------------------------------------
include(${rapids-cmake-dir}/json/parse.cmake)

# The test names and sources are in the JSON files.
AddJSONTests(FILE tests.json)

# These tests depend on a build option, so the condition is here and the sources are in JSON.
if(BUILD_MG_ALGOS)
  AddJSONTests(FILE mg_algo_tests.json)
endif()
if(BUILD_CAGRA_HNSWLIB)
  AddJSONTests(FILE cagra_hnswlib_tests.json)
endif()

# ##################################################################################################
# * test options ----------------------------------------------------------------------------------

# Link libraries
if(BUILD_CAGRA_HNSWLIB)
  target_link_libraries(HNSW_C_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(HNSW_C_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB)
endif()
target_link_libraries(cuvs_c_test PRIVATE CUDA::cudart_static)
target_link_libraries(cuvs_c_resource_pool_test PRIVATE CUDA::cudart_static)
target_link_libraries(cuvs_c_resource_stream_pool_test PRIVATE CUDA::cudart_static)

# ##################################################################################################
# * Validate installed headers are listed in `all.h`

include(cmake/header_check.cmake)
cuvs_c_add_header_check("${CUVS_C_SOURCE_DIR}" "cuvs/core/all.h" INSTALL_COMPONENT_SET testing)

# ##################################################################################################
# * Install Tests ---------------------------------------------------------------

if(PROJECT_IS_TOP_LEVEL)
  rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/gtests/libcuvs)
endif()
