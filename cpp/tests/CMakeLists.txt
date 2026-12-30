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

# Shared CUDA device ops linked into every C++ test (including test_utils.cuh GPU match)
add_library(cuvs_test_device_ops OBJECT cuvs_test_device_ops.cu)
target_link_libraries(
  cuvs_test_device_ops PRIVATE raft::raft rmm::rmm Threads::Threads
                               $<TARGET_NAME_IF_EXISTS:conda_env>
)
set_target_properties(
  cuvs_test_device_ops
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
target_compile_options(
  cuvs_test_device_ops
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
          "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
)
target_include_directories(cuvs_test_device_ops PRIVATE "${CUVS_SOURCE_DIR}/tests")

# Shared CUDA test helpers (RNG + naive_knn) so host-only C++ tests compile with g++
add_library(cuvs_test_helpers OBJECT cuvs_test_helpers.cu)

add_library(cuvs_reachability_test_helper OBJECT neighbors/reachability_test_helper.cu)
target_link_libraries(
  cuvs_reachability_test_helper
  PRIVATE cuvs::cuvs
          raft::raft
          $<TARGET_NAME_IF_EXISTS:nvidia::cutlass::cutlass>
          Threads::Threads
          ${CUVS_CTK_MATH_DEPENDENCIES}
          $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX>
          $<TARGET_NAME_IF_EXISTS:conda_env>
)
set_target_properties(
  cuvs_reachability_test_helper
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
target_compile_options(
  cuvs_reachability_test_helper
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
          "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
)
target_include_directories(cuvs_reachability_test_helper PRIVATE "${CUVS_SOURCE_DIR}/tests")
target_link_libraries(
  cuvs_test_helpers
  PRIVATE cuvs::cuvs raft::raft Threads::Threads ${CUVS_CTK_MATH_DEPENDENCIES}
          $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX> $<TARGET_NAME_IF_EXISTS:conda_env>
)
set_target_properties(
  cuvs_test_helpers
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
target_compile_options(
  cuvs_test_helpers
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
          "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
)
target_include_directories(cuvs_test_helpers PRIVATE "${CUVS_SOURCE_DIR}/tests")

function(ConfigureTest)

  set(options NOCUDA FETCH_CODEBOOKS RUN_SERIAL)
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

  if(_CUVS_TEST_NOCUDA)
    set(TEST_NAME "${_CUVS_TEST_NAME}_NOCUDA")
  else()
    set(TEST_NAME ${_CUVS_TEST_NAME})
  endif()

  add_executable(${TEST_NAME} ${_CUVS_TEST_PATH})
  target_link_libraries(
    ${TEST_NAME}
    PRIVATE cuvs
            cuvs::cuvs
            raft::raft
            rtcx::rtcx
            GTest::gtest
            cuvs_test_main
            $<$<NOT:$<BOOL:${_CUVS_TEST_NOCUDA}>>:cuvs_test_device_ops>
            Threads::Threads
            ${CMAKE_DL_LIBS}
            ${CUVS_CTK_MATH_DEPENDENCIES}
            $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX>
            $<TARGET_NAME_IF_EXISTS:conda_env>
            ${_CUVS_TEST_ADDITIONAL_DEP}
            $<TARGET_NAME_IF_EXISTS:nvidia::cutlass::cutlass>
  )
  set_target_properties(
    ${TEST_NAME}
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "$<BUILD_INTERFACE:${CUVS_BINARY_DIR}/gtests>"
               INSTALL_RPATH "\$ORIGIN/../../../lib"
               CXX_STANDARD 20
               CXX_STANDARD_REQUIRED ON
               CUDA_STANDARD 20
               CUDA_STANDARD_REQUIRED ON
  )
  target_compile_options(
    ${TEST_NAME}
    PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
            "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
            "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
  )

  if(_CUVS_TEST_NOCUDA)
    target_compile_definitions(${TEST_NAME} PRIVATE "CUVS_DISABLE_CUDA")
  else()
    target_compile_definitions(${TEST_NAME} PRIVATE "CUVS_TEST_HAS_DEVICE_OPS")
  endif()

  if(_CUVS_TEST_FETCH_CODEBOOKS)
    set(CODEBOOKS 384_int8_pq_pivots.bin 384_int8_pq_pivots.bin_rotation_matrix.bin
                  64_float_pq_pivots.bin 64_float_pq_pivots.bin_rotation_matrix.bin
    )

    foreach(CODEBOOK ${CODEBOOKS})
      set(CODEBOOK_PATH
          ${CUVS_BINARY_DIR}/tests/data/neighbors/ann_vamana/randomized_codebooks/${CODEBOOK}
      )
      if(NOT EXISTS ${CODEBOOK_PATH})
        file(
          DOWNLOAD
          https://data.rapids.ai/cuvs/tests/data/neighbors/ann_vamana/randomized_codebooks/${CODEBOOK}
          ${CODEBOOK_PATH}
        )
      endif()
    endforeach()

    target_compile_definitions(${TEST_NAME} PRIVATE TEST_DATA_DIR="${CUVS_BINARY_DIR}/tests/data/")
  endif()

  target_include_directories(${TEST_NAME} PUBLIC "$<BUILD_INTERFACE:${CUVS_SOURCE_DIR}/tests>")

  rapids_test_add(
    NAME ${TEST_NAME}
    COMMAND ${TEST_NAME}
    GPUS ${_CUVS_TEST_GPUS}
    PERCENT ${_CUVS_TEST_PERCENT}
    INSTALL_COMPONENT_SET testing
  )

  if(_CUVS_TEST_RUN_SERIAL)
    set_tests_properties(${TEST_NAME} PROPERTIES RUN_SERIAL ON)
  endif()
endfunction()

# ##################################################################################################
# test sources ##################################################################################
# ##################################################################################################

ConfigureTest(
  NAME NEIGHBORS_TEST
  PATH neighbors/brute_force.cpp
       neighbors/brute_force_update.cpp
       neighbors/sparse_stream.cpp
       neighbors/brute_force_prefiltered.cpp
       neighbors/sparse_brute_force.cpp
       neighbors/refine.cpp
       neighbors/distance_nn.cu
       neighbors/knn_merge_parts.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 25
)
target_compile_definitions(NEIGHBORS_TEST PRIVATE CUVS_CUTILE_ENABLED=${CUVS_CUTILE_ENABLED})

ConfigureTest(
  NAME NEIGHBORS_TIERED_INDEX_TEST
  PATH neighbors/tiered_index.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

add_library(cuvs_cluster_test_blobs OBJECT cluster/kmeans_test_blobs.cpp)
target_link_libraries(
  cuvs_cluster_test_blobs
  PRIVATE cuvs::cuvs raft::raft Threads::Threads ${CUVS_CTK_MATH_DEPENDENCIES}
          $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX> $<TARGET_NAME_IF_EXISTS:conda_env>
)
set_target_properties(
  cuvs_cluster_test_blobs
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
target_compile_options(
  cuvs_cluster_test_blobs
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
          "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
)
target_include_directories(cuvs_cluster_test_blobs PRIVATE "${CUVS_SOURCE_DIR}/tests")

ConfigureTest(
  NAME CLUSTER_TEST
  PATH cluster/kmeans.cpp
       cluster/cluster_cost.cpp
       cluster/kmeans_balanced.cu
       cluster/kmeans_superkmeans.cpp
       cluster/kmeans_find_k.cpp
       cluster/gmm.cpp
       cluster/kmeans_predict_batching.cpp
       cluster/kmeans_batch_loader.cpp
       cluster/linkage.cu
       cluster/connect_knn.cpp
       cluster/spectral.cpp
  ADDITIONAL_DEP
    cuvs_cluster_test_blobs
    cuvs_test_helpers
    cuvs_reachability_test_helper
  GPUS 1
  PERCENT 50
)

ConfigureTest(
  NAME CUTILE_SMOKE_TEST
  PATH detail/jit_lto/cutile_smoke.cpp
  GPUS 1
  PERCENT 5
)
target_compile_definitions(
  CUTILE_SMOKE_TEST
  PRIVATE CUVS_CUTILE_ENABLED=${CUVS_CUTILE_ENABLED}
          CUVS_CUTILE_SM103_ENABLED=${CUVS_CUTILE_SM103_ENABLED}
          CUVS_CUTILE_SM107_ENABLED=${CUVS_CUTILE_SM107_ENABLED}
)
if(CUVS_CUTILE_ENABLED)
  # These are intentionally library-private implementation symbols. Build the smoke executable with
  # the generated fragment registrations and planner implementation so it can exercise them without
  # exporting the cuTile internals from libcuvs.
  target_sources(
    CUTILE_SMOKE_TEST PRIVATE ${cutile_smoke_files}
                              "${CUVS_SOURCE_DIR}/src/detail/jit_lto/TileAlgorithmPlanner.cpp"
  )
  target_include_directories(CUTILE_SMOKE_TEST PRIVATE "${cutile_smoke_generated_dir}")
  add_dependencies(CUTILE_SMOKE_TEST cutile_smoke_gen)
endif()

ConfigureTest(
  NAME NEIGHBORS_ANN_IVF_FLAT_UDF_TEST
  PATH neighbors/ann_ivf_flat/test_udf.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_IVF_FLAT_TEST
  PATH neighbors/ann_ivf_flat/test_float_int64_t.cpp
       neighbors/ann_ivf_flat/test_half_int64_t.cpp
       neighbors/ann_ivf_flat/test_int8_t_int64_t.cpp
       neighbors/ann_ivf_flat/test_uint8_t_int64_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 10
)

ConfigureTest(
  NAME NEIGHBORS_ANN_IVF_BINARY_TEST
  PATH neighbors/ann_ivf_binary.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_IVF_SQ_TEST
  PATH neighbors/ann_ivf_sq/test_float_int64_t.cpp neighbors/ann_ivf_sq/test_half_int64_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_IVF_PQ_TEST
  PATH neighbors/ann_ivf_pq/test_float_int64_t.cpp neighbors/ann_ivf_pq/test_int8_t_int64_t.cpp
       neighbors/ann_ivf_pq/test_uint8_t_int64_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_IVF_RABITQ_TEST
  PATH neighbors/ann_ivf_rabitq/test_float_int64_t.cpp neighbors/ann_ivf_rabitq/test_exact_match.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_SCANN_TEST
  PATH neighbors/ann_scann/test_float_int64_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_BRUTE_FORCE_TEST
  PATH neighbors/ann_brute_force/test_float.cpp neighbors/ann_brute_force/test_half.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 10
)

ConfigureTest(
  NAME CORE_ROARING_ALLOWLIST_TEST
  PATH neighbors/roaring_allowlist.cu
  ADDITIONAL_DEP cuco::cuco
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_BUGS_TEST
  PATH neighbors/ann_cagra/bug_extreme_inputs_oob.cpp
       neighbors/ann_cagra/bug_multi_cta_crash.cpp
       neighbors/ann_cagra/bug_graph_smaller_than_dataset.cpp
       neighbors/ann_cagra/bug_iterative_cagra_build.cpp
       neighbors/ann_cagra/bug_issue_93_reproducer.cpp
       neighbors/ann_cagra/bug_issue_2523_hashmap_bitlen.cpp
       neighbors/ann_cagra/bug_nan_queries_multi_kernel.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 10
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_FLOAT_UINT32_TEST
  PATH neighbors/ann_cagra/test_float_uint32_t.cpp neighbors/ann_cagra/test_iterative_cagra_q.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_JACCARD_TEST
  PATH neighbors/ann_cagra/test_jaccard.cpp
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_FILTER_UDF_TEST
  PATH neighbors/ann_cagra/test_filter_udf.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_HELPERS_TEST
  PATH neighbors/ann_cagra/test_optimize_uint32_t.cu neighbors/ann_cagra/test_batch_load_iterator.cu
       neighbors/ann_cagra/test_serialize_dataset_layouts.cu
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_MERGE_TEST
  PATH neighbors/ann_cagra/test_merge_fastener.cu
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_HALF_UINT32_TEST
  PATH neighbors/ann_cagra/test_half_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_INT8_UINT32_TEST
  PATH neighbors/ann_cagra/test_int8_t_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_UINT8_UINT32_TEST
  PATH neighbors/ann_cagra/test_uint8_t_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_CAGRA_BBQ_UINT32_TEST
  PATH neighbors/ann_cagra/test_bbq_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_NN_DESCENT_TEST
  PATH neighbors/ann_nn_descent/test_convergence.cpp
       neighbors/ann_nn_descent/test_float_uint32_t.cpp
       neighbors/ann_nn_descent/test_int8_t_uint32_t.cpp
       neighbors/ann_nn_descent/test_uint8_t_uint32_t.cpp
       neighbors/ann_nn_descent/test_bbq_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers cuvs_reachability_test_helper
  GPUS 1
  PERCENT 5
)

add_library(ann_gpipnn_test_helpers OBJECT neighbors/ann_gpipnn/ann_gpipnn_helpers.cu)
target_link_libraries(
  ann_gpipnn_test_helpers
  PRIVATE cuvs::cuvs
          raft::raft
          Threads::Threads
          ${CUVS_CTK_MATH_DEPENDENCIES}
          $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX>
          $<TARGET_NAME_IF_EXISTS:conda_env>
          $<TARGET_NAME_IF_EXISTS:nvidia::cutlass::cutlass>
)
set_target_properties(
  ann_gpipnn_test_helpers
  PROPERTIES CXX_STANDARD 20
             CXX_STANDARD_REQUIRED ON
             CUDA_STANDARD 20
             CUDA_STANDARD_REQUIRED ON
)
target_compile_options(
  ann_gpipnn_test_helpers
  PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:${CUVS_CXX_FLAGS}>"
          "$<$<COMPILE_LANGUAGE:CUDA>:${CUVS_CUDA_FLAGS}>"
          "$<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CONFIG:Debug>>:${CUVS_DEBUG_CUDA_FLAGS}>"
)
target_include_directories(ann_gpipnn_test_helpers PRIVATE "${CUVS_SOURCE_DIR}/tests")

ConfigureTest(
  NAME NEIGHBORS_ANN_GPIPNN_FLOAT_UINT32_TEST
  PATH neighbors/ann_gpipnn/test_float_uint32_t.cpp
  ADDITIONAL_DEP ann_gpipnn_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_GPIPNN_HALF_UINT32_TEST
  PATH neighbors/ann_gpipnn/test_half_uint32_t.cpp
  ADDITIONAL_DEP ann_gpipnn_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_GPIPNN_INT8_UINT32_TEST
  PATH neighbors/ann_gpipnn/test_int8_t_uint32_t.cpp
  ADDITIONAL_DEP ann_gpipnn_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_ANN_VAMANA_FLOAT_UINT32_TEST
  PATH neighbors/ann_vamana/test_float_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
  FETCH_CODEBOOKS
)

ConfigureTest(
  NAME NEIGHBORS_ANN_VAMANA_INT8_UINT32_TEST
  PATH neighbors/ann_vamana/test_int8_t_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
  FETCH_CODEBOOKS
)

ConfigureTest(
  NAME NEIGHBORS_ANN_VAMANA_UINT8_UINT32_TEST
  PATH neighbors/ann_vamana/test_uint8_t_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
  FETCH_CODEBOOKS
)

ConfigureTest(
  NAME NEIGHBORS_ANN_VAMANA_HALF_UINT32_TEST
  PATH neighbors/ann_vamana/test_half_uint32_t.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
  FETCH_CODEBOOKS
)

ConfigureTest(
  NAME NEIGHBORS_BALL_COVER_TEST
  PATH neighbors/ball_cover.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_EPSILON_NEIGHBORHOOD_TEST
  PATH neighbors/epsilon_neighborhood.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 10
)

ConfigureTest(
  NAME NEIGHBORS_ALL_NEIGHBORS_TEST
  PATH neighbors/all_neighbors/test_float.cpp
  ADDITIONAL_DEP cuvs_test_helpers cuvs_reachability_test_helper
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME NEIGHBORS_DYNAMIC_BATCHING_TEST
  PATH neighbors/dynamic_batching/test_brute_force.cpp neighbors/dynamic_batching/test_cagra.cpp
       neighbors/dynamic_batching/test_ivf_flat.cpp neighbors/dynamic_batching/test_ivf_pq.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 5
)

if(BUILD_CAGRA_HNSWLIB)
  ConfigureTest(
    NAME NEIGHBORS_HNSW_TEST
    PATH neighbors/hnsw.cpp
    ADDITIONAL_DEP cuvs_test_helpers
    GPUS 1
    PERCENT 5
  )
  target_link_libraries(NEIGHBORS_HNSW_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(NEIGHBORS_HNSW_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB)

  ConfigureTest(
    NAME NEIGHBORS_ANN_HNSW_ACE_FLOAT_UINT32_TEST
    PATH neighbors/ann_hnsw_ace/test_float_uint32_t.cpp
    ADDITIONAL_DEP cuvs_test_helpers
    GPUS 1
    PERCENT 5
  )
  target_link_libraries(NEIGHBORS_ANN_HNSW_ACE_FLOAT_UINT32_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(
    NEIGHBORS_ANN_HNSW_ACE_FLOAT_UINT32_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB
  )

  ConfigureTest(
    NAME NEIGHBORS_ANN_HNSW_ACE_HALF_UINT32_TEST
    PATH neighbors/ann_hnsw_ace/test_half_uint32_t.cpp
    ADDITIONAL_DEP cuvs_test_helpers
    GPUS 1
    PERCENT 5
  )
  target_link_libraries(NEIGHBORS_ANN_HNSW_ACE_HALF_UINT32_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(
    NEIGHBORS_ANN_HNSW_ACE_HALF_UINT32_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB
  )

  ConfigureTest(
    NAME NEIGHBORS_ANN_HNSW_ACE_INT8_UINT32_TEST
    PATH neighbors/ann_hnsw_ace/test_int8_t_uint32_t.cpp
    ADDITIONAL_DEP cuvs_test_helpers
    GPUS 1
    PERCENT 5
  )
  target_link_libraries(NEIGHBORS_ANN_HNSW_ACE_INT8_UINT32_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(
    NEIGHBORS_ANN_HNSW_ACE_INT8_UINT32_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB
  )

  ConfigureTest(
    NAME NEIGHBORS_ANN_HNSW_ACE_UINT8_UINT32_TEST
    PATH neighbors/ann_hnsw_ace/test_uint8_t_uint32_t.cpp
    ADDITIONAL_DEP cuvs_test_helpers
    GPUS 1
    PERCENT 5
  )
  target_link_libraries(NEIGHBORS_ANN_HNSW_ACE_UINT8_UINT32_TEST PRIVATE hnswlib::hnswlib)
  target_compile_definitions(
    NEIGHBORS_ANN_HNSW_ACE_UINT8_UINT32_TEST PUBLIC CUVS_BUILD_CAGRA_HNSWLIB
  )
endif()

if(BUILD_MG_ALGOS)
  ConfigureTest(
    NAME NEIGHBORS_MG_TEST
    PATH neighbors/mg/test_float.cpp neighbors/mg/test_cagra_padded_host.cpp
    GPUS 1
    PERCENT 100
    ADDITIONAL_DEP
      cuvs_test_helpers
      NCCL::NCCL
      RUN_SERIAL
  )

  ConfigureTest(
    NAME CLUSTER_KMEANS_MG_TEST
    PATH cluster/kmeans_mg.cpp
    GPUS 1
    PERCENT 100
    ADDITIONAL_DEP
      cuvs_cluster_test_blobs
      cuvs_test_helpers
      NCCL::NCCL
      RUN_SERIAL
  )

  # The MNMG (multi-node multi-GPU) kmeans test depends on the distributed (UCXX) dependencies.
  if(BUILD_MNMG_TESTS)
    if(NOT TARGET ucx::ucp)
      find_package(ucx REQUIRED)
    endif()

    if(NOT TARGET ucxx::ucxx)
      find_package(ucxx REQUIRED)
    endif()

    ConfigureTest(
      NAME CLUSTER_KMEANS_MNMG_TEST
      PATH cluster/kmeans_mnmg.cpp
      GPUS 1
      PERCENT 100
      ADDITIONAL_DEP
        cuvs_cluster_test_blobs
        cuvs_test_helpers
        NCCL::NCCL
        ucx::ucp
        ucx::ucs
        ucxx::ucxx
        RUN_SERIAL
    )
  endif()
endif()

ConfigureTest(
  NAME DISTANCE_TEST
  PATH distance/distance_base.cu
       distance/dist_canberra.cpp
       distance/dist_correlation.cpp
       distance/dist_cos.cpp
       distance/dist_hamming.cpp
       distance/dist_hellinger.cpp
       distance/dist_inner_product.cpp
       distance/dist_jensen_shannon.cpp
       distance/dist_kl_divergence.cpp
       distance/dist_l1.cpp
       distance/dist_l2_exp.cpp
       distance/dist_l2_sqrt_exp.cpp
       distance/dist_l_inf.cpp
       distance/dist_lp_unexp.cpp
       distance/dist_russell_rao.cpp
       distance/gram.cpp
       distance/kde.cpp
       distance/masked_nn.cu
       distance/rowwise_distance.cpp
       distance/sparse_distance.cpp
       sparse/gram.cpp
       sparse/neighbors/cross_component_nn.cu
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 60
)

ConfigureTest(
  NAME PREPROCESSING_TEST
  PATH preprocessing/scalar_quantization.cpp
       preprocessing/binary_quantization.cpp
       preprocessing/spectral_embedding.cpp
       preprocessing/product_quantization.cpp
       preprocessing/rabitq_quantization.cpp
       preprocessing/pca.cpp
       preprocessing/bbq_quantization.cpp
  ADDITIONAL_DEP cuvs_test_helpers
  GPUS 1
  PERCENT 10
)

ConfigureTest(
  NAME STATS_TEST
  PATH stats/trustworthiness.cpp stats/silhouette_score.cpp
  GPUS 1
  PERCENT 5
)

ConfigureTest(
  NAME UTIL_TEST
  PATH util/file_io_test.cpp util/host_memory_test.cpp
  GPUS 1
  PERCENT 5
)

# ##################################################################################################
# Install tests ####################################################################################
# ##################################################################################################
rapids_test_install_relocatable(INSTALL_COMPONENT_SET testing DESTINATION bin/gtests/libcuvs)
