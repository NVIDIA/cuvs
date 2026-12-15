# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2021-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# ##################################################################################################
# enable testing ################################################################################
# ##################################################################################################
enable_testing()
include(rapids-test)
rapids_test_init()

# Shared gtest entry point, optionally reporting peak RMM memory usage (see test_main.cpp)
add_library(cuvs_test_main OBJECT test_main.cpp)
target_link_libraries(
  cuvs_test_main PRIVATE rmm::rmm GTest::gtest $<TARGET_NAME_IF_EXISTS:conda_env>
)
set_target_properties(cuvs_test_main PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)

# Declares the tests that are listed in a JSON file. The JSON file is the source of truth for the
# test names and the sources of each test:
#
# { "tests": { "<NAME>": { "srcs": ["<source>", ...] }, ... } }
#
# Options that are specific to a test are set after the declaration, in the "test options" section.
function(AddJSONTests)
  set(options)
  set(oneValueArgs FILE)
  set(multiValueArgs ADDITIONAL_DEP)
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
      PRIVATE cuvs
              cuvs::cuvs
              raft::raft
              rtcx::rtcx
              GTest::gtest
              cuvs_test_main
              Threads::Threads
              ${CUVS_CTK_MATH_DEPENDENCIES}
              $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX>
              $<TARGET_NAME_IF_EXISTS:conda_env>
              ${_CUVS_JSON_ADDITIONAL_DEP}
              $<TARGET_NAME_IF_EXISTS:nvidia::cutlass::cutlass>
    )
    set_target_properties(
      ${_test_name}
      PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${CUVS_BINARY_DIR}/gtests>"
                 INSTALL_RPATH "\$ORIGIN/../../../lib"
                 CXX_STANDARD 20
                 CXX_STANDARD_REQUIRED ON
                 CUDA_STANDARD 20
                 CUDA_STANDARD_REQUIRED ON
    )
    target_compile_options(
      ${_test_name}
      PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
              "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
              "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
    )
    target_include_directories(${_test_name} PUBLIC "$<BUILD_INTERFACE:${CUVS_SOURCE_DIR}/tests>")

    # The default GPU reservation. Use rapids_test_gpu_requirements to override it.
    rapids_test_add(
      NAME ${_test_name}
      COMMAND ${_test_name}
      GPUS 1
      PERCENT 100
      INSTALL_COMPONENT_SET testing
    )
  endforeach()
endfunction()

# ##################################################################################################
# test sources ##################################################################################
# ##################################################################################################
include(${rapids-cmake-dir}/json/parse.cmake)

# The test names and sources are in the JSON files.
AddJSONTests(FILE tests.json)

# These tests depend on a build option, so the condition is here and the sources are in JSON.
if(BUILD_CAGRA_HNSWLIB)
  AddJSONTests(FILE cagra_hnswlib_tests.json)
endif()

if(BUILD_MG_ALGOS)
  AddJSONTests(FILE mg_algo_tests.json ADDITIONAL_DEP NCCL::NCCL)

  # The MNMG (multi-node multi-GPU) kmeans test depends on the distributed (UCXX) dependencies.
  if(BUILD_MNMG_TESTS)
    if(NOT TARGET ucx::ucp)
      find_package(ucx REQUIRED)
    endif()

    if(NOT TARGET ucxx::ucxx)
      find_package(ucxx REQUIRED)
    endif()

    AddJSONTests(
      FILE mnmg_tests.json ADDITIONAL_DEP NCCL::NCCL ucx::ucp ucx::ucs ucxx::ucxx
    )
  endif()
endif()

# ##################################################################################################
# test options ##################################################################################
# ##################################################################################################

# GPU reservation: the default is 1 GPU and 100 percent of its memory
rapids_test_gpu_requirements(NEIGHBORS_ANN_SCANN_TEST GPUS 1 PERCENT 1)
rapids_test_gpu_requirements(NEIGHBORS_ANN_VAMANA_TEST GPUS 1 PERCENT 10)
rapids_test_gpu_requirements(NEIGHBORS_ANN_CAGRA_JACCARD_TEST GPUS 1 PERCENT 30)

# Tests that cannot run at the same time as other tests
foreach(_cuvs_serial_test NEIGHBORS_MG_TEST CLUSTER_KMEANS_MG_TEST CLUSTER_KMEANS_MNMG_TEST)
  if(TARGET ${_cuvs_serial_test})
    set_tests_properties(${_cuvs_serial_test} PROPERTIES RUN_SERIAL ON)
  endif()
endforeach()

# Compile definitions
target_compile_definitions(NEIGHBORS_TEST PRIVATE CUVS_CUTILE_ENABLED=${CUVS_CUTILE_ENABLED})
target_compile_definitions(
  CUTILE_SMOKE_TEST
  PRIVATE CUVS_CUTILE_ENABLED=${CUVS_CUTILE_ENABLED}
          CUVS_CUTILE_SM103_ENABLED=${CUVS_CUTILE_SM103_ENABLED}
          CUVS_CUTILE_SM107_ENABLED=${CUVS_CUTILE_SM107_ENABLED}
)

# Link libraries
target_link_libraries(CORE_ROARING_ALLOWLIST_TEST PRIVATE cuco::cuco)

# The vamana tests read the randomized codebooks from the test data directory.
set(CODEBOOKS 384_int8_pq_pivots.bin 384_int8_pq_pivots.bin_rotation_matrix.bin
              64_float_pq_pivots.bin 64_float_pq_pivots.bin_rotation_matrix.bin
)
foreach(CODEBOOK ${CODEBOOKS})
  file(
    DOWNLOAD
    https://data.rapids.ai/cuvs/tests/data/neighbors/ann_vamana/randomized_codebooks/${CODEBOOK}
    ${CUVS_BINARY_DIR}/tests/data/neighbors/ann_vamana/randomized_codebooks/${CODEBOOK}
  )
endforeach()
target_compile_definitions(
  NEIGHBORS_ANN_VAMANA_TEST PRIVATE TEST_DATA_DIR="${CUVS_BINARY_DIR}/tests/data/"
)

if(BUILD_CAGRA_HNSWLIB)
  foreach(
    _cuvs_hnsw_test
    NEIGHBORS_HNSW_TEST
    NEIGHBORS_ANN_HNSW_ACE_FLOAT_UINT32_TEST
    NEIGHBORS_ANN_HNSW_ACE_HALF_UINT32_TEST
    NEIGHBORS_ANN_HNSW_ACE_INT8_UINT32_TEST
    NEIGHBORS_ANN_HNSW_ACE_UINT8_UINT32_TEST
  )
    target_link_libraries(${_cuvs_hnsw_test} PRIVATE hnswlib::hnswlib)
    target_compile_definitions(${_cuvs_hnsw_test} PUBLIC CUVS_BUILD_CAGRA_HNSWLIB)
  endforeach()
endif()

if(CUVS_CUTILE_ENABLED)
  # These are intentionally library-private implementation symbols. Build the smoke executable with
  # the generated fragment registrations and planner implementation so it can exercise them without
  # exporting the cuTile internals from libcuvs.
  target_sources(
    CUTILE_SMOKE_TEST PRIVATE ${cutile_smoke_files}
                              "${CUVS_SOURCE_DIR}/src/detail/jit_lto/TileAlgorithmPlanner.cpp"
  )
  target_include_directories(CUTILE_SMOKE_TEST PRIVATE "${cutile_smoke_generated_dir}")
endif()

# ##################################################################################################
# Install tests ####################################################################################
# ##################################################################################################
rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/gtests/libcuvs)
