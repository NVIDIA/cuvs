# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/compute_matrix_product.cmake)

function(_cutile_fragment_tag_header_files output_var)
  set(${output_var} "")
  foreach(_header IN LISTS ARGN)
    if(NOT _header MATCHES "^(\".*\"|<.*>)$")
      set(_header "\"${_header}\"")
    endif()
    string(APPEND ${output_var} "#include ${_header}\n")
  endforeach()
  set(${output_var}
      "${${output_var}}"
      PARENT_SCOPE
  )
endfunction()

# Probes the toolchain for cuTile support and records the result in the CUVS_CUTILE_* global
# properties. Before CUDA 13.1, which is the first release with tileiras, missing prerequisites
# disable cuTile. From CUDA 13.1 on they fail configuration, so that a build cannot silently ship
# without the cuTile kernels.
function(_cutile_detect)
  set_property(GLOBAL PROPERTY CUVS_CUTILE_ENABLED 0)

  list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../thirdparty/cmake")
  find_package(CUDAToolkit REQUIRED)
  if(CUDAToolkit_VERSION VERSION_LESS 13.0)
    message(STATUS "cuTile disabled: requires CUDA 13.0+ (found ${CUDAToolkit_VERSION}).")
    return()
  endif()
  if(CUDAToolkit_VERSION VERSION_LESS 13.1)
    set(missing_level STATUS)
    set(missing_prefix "cuTile disabled")
  else()
    set(missing_level FATAL_ERROR)
    set(missing_prefix "cuTile is required with CUDA 13.1+ (found ${CUDAToolkit_VERSION})")
  endif()

  cuvs_find_build_python(python)
  execute_process(
    COMMAND "${python}" -c "import cuda.tile"
    RESULT_VARIABLE import_result
    ERROR_VARIABLE import_error
    OUTPUT_QUIET ERROR_STRIP_TRAILING_WHITESPACE
  )
  if(NOT import_result EQUAL 0)
    message(
      ${missing_level}
      "${missing_prefix}: cuda.tile (cuTile Python) is not importable by ${python}. "
      "Install cutile-python and cuda-tileiras (conda), or cuda-tile[tileiras] (pip).\n"
      "Import error: ${import_error}"
    )
    return()
  endif()

  message(STATUS "Using cuTile Python: ${python}")
  set_property(GLOBAL PROPERTY CUVS_CUTILE_ENABLED 1)
  set_property(GLOBAL PROPERTY CUVS_CUTILE_PYTHON "${python}")
  if(TARGET CUDA::bin2c)
    set_property(GLOBAL PROPERTY CUVS_CUTILE_BIN2C "$<TARGET_FILE:CUDA::bin2c>")
  else()
    set_property(GLOBAL PROPERTY CUVS_CUTILE_BIN2C "")
  endif()
endfunction()

# Returns whether cuTile can be built, and the python interpreter and bin2c to build it with, in the
# named output variables. The toolchain is only probed on the first call.
function(cuvs_cutile_setup enabled_var python_var bin2c_var)
  get_property(
    probed GLOBAL
    PROPERTY CUVS_CUTILE_ENABLED
    SET
  )
  if(NOT probed)
    _cutile_detect()
  endif()

  get_property(enabled GLOBAL PROPERTY CUVS_CUTILE_ENABLED)
  get_property(python GLOBAL PROPERTY CUVS_CUTILE_PYTHON)
  get_property(bin2c GLOBAL PROPERTY CUVS_CUTILE_BIN2C)
  set(${enabled_var}
      "${enabled}"
      PARENT_SCOPE
  )
  set(${python_var}
      "${python}"
      PARENT_SCOPE
  )
  set(${bin2c_var}
      "${bin2c}"
      PARENT_SCOPE
  )
endfunction()

function(_cutile_ensure_embed_tool)
  if(NOT TARGET cuvs_cutile_embed)
    add_executable(
      cuvs_cutile_embed EXCLUDE_FROM_ALL "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cutile_embed_zstd.cpp"
    )
    if(TARGET zstd::libzstd_static)
      target_link_libraries(cuvs_cutile_embed PRIVATE zstd::libzstd_static)
    else()
      target_link_libraries(cuvs_cutile_embed PRIVATE zstd)
    endif()
    set_target_properties(cuvs_cutile_embed PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  endif()
endfunction()

function(_cutile_make_python_args output_var)
  set(_python_args
      --format
      "${output_format}"
      --data-type
      "${data_type}"
      --metric
      "${metric}"
      --index-type
      "${index_type}"
      --tile-m
      "${tile_m}"
      --tile-n
      "${tile_n}"
      --tile-k
      "${tile_k}"
      --gpu-code
      "${gpu_code}"
  )
  if(DEFINED matrix_layout AND NOT "${matrix_layout}" STREQUAL "")
    list(APPEND _python_args --matrix-layout "${matrix_layout}")
  endif()
  if(DEFINED occupancy AND NOT "${occupancy}" STREQUAL "")
    list(APPEND _python_args --occupancy "${occupancy}")
  endif()
  if(DEFINED num_ctas AND NOT "${num_ctas}" STREQUAL "")
    list(APPEND _python_args --num-ctas "${num_ctas}")
  endif()
  if(CUDA_ENABLE_LINEINFO)
    list(APPEND _python_args --lineinfo)
  endif()
  set(${output_var}
      "${_python_args}"
      PARENT_SCOPE
  )
endfunction()

function(process_cutile_matrix_entry cubin_list_var defs_var entry_index bundle_id)
  set(options)
  set(one_value KERNEL_DIR KERNEL_BASENAME KERNEL_PYTHON EXPORT_SCRIPT OUTPUT_DIRECTORY
                FRAGMENT_TAG_FORMAT_CUBIN MATRIX_JSON_ENTRY PYTHON BIN2C
  )
  set(multi_value FRAGMENT_TAG_HEADER_FILES)
  cmake_parse_arguments(_CUTILE "${options}" "${one_value}" "${multi_value}" ${ARGN})

  populate_matrix_variables("${_CUTILE_MATRIX_JSON_ENTRY}")

  if(NOT register STREQUAL "cubin")
    message(FATAL_ERROR "Unknown cuTile register kind ")
  endif()
  string(CONFIGURE "${_CUTILE_FRAGMENT_TAG_FORMAT_CUBIN}" fragment_tag @ONLY)
  set(fragment_entry_type "cuvs::detail::jit_lto::StaticCubinFragmentEntry<${fragment_tag}>")

  string(CONFIGURE "${artifact_basename}" _artifact_basename @ONLY)
  set(_artifact_stem "${_CUTILE_KERNEL_BASENAME}_${_artifact_basename}")
  set(_artifact_file "${_CUTILE_OUTPUT_DIRECTORY}/${_artifact_stem}.${artifact_ext}")

  _cutile_make_python_args(_python_args)

  set(_export_python_executable "${_CUTILE_PYTHON}")
  if(DEFINED python_executable AND NOT "${python_executable}" STREQUAL "")
    string(CONFIGURE "${python_executable}" _export_python_executable @ONLY)
  endif()

  if(DEFINED prebuilt_artifact AND NOT "${prebuilt_artifact}" STREQUAL "")
    string(CONFIGURE "${prebuilt_artifact}" _prebuilt_artifact @ONLY)
    if(NOT IS_ABSOLUTE "${_prebuilt_artifact}")
      set(_prebuilt_artifact "${_CUTILE_KERNEL_DIR}/${_prebuilt_artifact}")
    endif()
    add_custom_command(
      OUTPUT "${_artifact_file}"
      COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${_prebuilt_artifact}" "${_artifact_file}"
      DEPENDS "${_prebuilt_artifact}"
      COMMENT "Copying prebuilt cuTile ${_CUTILE_KERNEL_BASENAME} ${output_format} ${data_type}"
      VERBATIM
    )
  else()
    add_custom_command(
      OUTPUT "${_artifact_file}"
      COMMAND "${_export_python_executable}" "${_CUTILE_KERNEL_DIR}/${_CUTILE_EXPORT_SCRIPT}"
              "${_artifact_file}" ${_python_args}
      WORKING_DIRECTORY "${_CUTILE_KERNEL_DIR}"
      DEPENDS "${_CUTILE_KERNEL_DIR}/${_CUTILE_EXPORT_SCRIPT}"
              "${_CUTILE_KERNEL_DIR}/${_CUTILE_KERNEL_PYTHON}"
      COMMENT "Exporting cuTile ${_CUTILE_KERNEL_BASENAME} ${output_format} ${data_type}"
      VERBATIM
    )
  endif()

  set(_bundle_ns "cuvs::detail::jit_lto::cutile_bundle_${bundle_id}")
  set(_def_str "")
  string(APPEND _def_str "template <>\n")
  string(APPEND _def_str "const uint8_t* const ${fragment_entry_type}::data = ${bundle_id}_data;\n")
  string(
    APPEND _def_str "template <>\n"
    "const size_t ${fragment_entry_type}::length = ${_bundle_ns}::file_ranges[${entry_index}][1];\n"
  )
  string(
    APPEND _def_str "template <>\n"
    "const size_t ${fragment_entry_type}::compressed_length = ${_bundle_ns}::compressed_size;\n"
  )
  string(
    APPEND
    _def_str
    "template <>\n"
    "const size_t ${fragment_entry_type}::bundle_offset = ${_bundle_ns}::file_ranges[${entry_index}][0];\n"
  )
  string(
    APPEND
    _def_str
    "template <>\n"
    "const size_t ${fragment_entry_type}::bundle_uncompressed_size = ${_bundle_ns}::uncompressed_size;\n"
  )
  string(APPEND _def_str "template <>\n"
         "const char* const ${fragment_entry_type}::compression = \"zstd\";\n"
  )
  string(APPEND _def_str "template <>\nconst int ${fragment_entry_type}::tile_m = ${tile_m};\n")
  string(APPEND _def_str "template <>\nconst int ${fragment_entry_type}::tile_n = ${tile_n};\n")
  string(APPEND _def_str "template <>\nconst int ${fragment_entry_type}::tile_k = ${tile_k};\n\n")

  list(APPEND ${cubin_list_var} "${_artifact_file}")
  set(${cubin_list_var}
      "${${cubin_list_var}}"
      PARENT_SCOPE
  )
  string(APPEND ${defs_var} "${_def_str}")
  set(${defs_var}
      "${${defs_var}}"
      PARENT_SCOPE
  )
endfunction()

function(generate_cutile_kernels source_list_var)
  set(options)
  set(one_value KERNEL_DIR KERNEL_BASENAME KERNEL_PYTHON EXPORT_SCRIPT OUTPUT_DIRECTORY
                MATRIX_JSON_FILE FRAGMENT_TAG_FORMAT_CUBIN PYTHON BIN2C
  )
  set(multi_value FRAGMENT_TAG_HEADER_FILES)
  cmake_parse_arguments(_CUTILE "${options}" "${one_value}" "${multi_value}" ${ARGN})

  if(NOT _CUTILE_KERNEL_BASENAME)
    message(FATAL_ERROR "generate_cutile_kernels: KERNEL_BASENAME is required")
  endif()
  if(NOT _CUTILE_KERNEL_PYTHON)
    message(FATAL_ERROR "generate_cutile_kernels: KERNEL_PYTHON is required")
  endif()

  _cutile_ensure_embed_tool()

  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_CUTILE_MATRIX_JSON_FILE}"
  )
  file(MAKE_DIRECTORY "${_CUTILE_OUTPUT_DIRECTORY}")

  compute_matrix_product(matrix_product MATRIX_JSON_FILE "${_CUTILE_MATRIX_JSON_FILE}")

  string(JSON len LENGTH "${matrix_product}")
  math(EXPR last "${len} - 1")

  set(_bundle_id "cuvs_cutile_${_CUTILE_KERNEL_BASENAME}_bundle")
  set(_bundle_cubins "")
  set(_bundle_defs "")
  set(_entry_idx 0)

  # cmake-lint: disable=C0103,E1120
  foreach(i RANGE "${last}")
    string(JSON matrix_json_entry GET "${matrix_product}" "${i}")
    string(JSON _entry_gpu_code ERROR_VARIABLE _no_gpu_code GET "${matrix_json_entry}" gpu_code)
    if(NOT _no_gpu_code AND _entry_gpu_code IN_LIST CUVS_CUTILE_EXCLUDED_GPU_CODES)
      continue()
    endif()
    process_cutile_matrix_entry(
      _bundle_cubins _bundle_defs "${_entry_idx}" "${_bundle_id}"
      KERNEL_DIR "${_CUTILE_KERNEL_DIR}"
      KERNEL_BASENAME "${_CUTILE_KERNEL_BASENAME}"
      KERNEL_PYTHON "${_CUTILE_KERNEL_PYTHON}"
      EXPORT_SCRIPT "${_CUTILE_EXPORT_SCRIPT}"
      OUTPUT_DIRECTORY "${_CUTILE_OUTPUT_DIRECTORY}"
      FRAGMENT_TAG_FORMAT_CUBIN "${_CUTILE_FRAGMENT_TAG_FORMAT_CUBIN}"
      FRAGMENT_TAG_HEADER_FILES ${_CUTILE_FRAGMENT_TAG_HEADER_FILES}
      MATRIX_JSON_ENTRY "${matrix_json_entry}" PYTHON "${_CUTILE_PYTHON}" BIN2C "${_CUTILE_BIN2C}"
    )
    math(EXPR _entry_idx "${_entry_idx} + 1")
  endforeach()

  set(_bundle_bin "${_CUTILE_OUTPUT_DIRECTORY}/${_bundle_id}.bin")
  set(_bundle_s "${_CUTILE_OUTPUT_DIRECTORY}/${_bundle_id}.s")
  set(_bundle_hpp "${_CUTILE_OUTPUT_DIRECTORY}/${_bundle_id}.hpp")
  set(_bundle_cpp "${_CUTILE_OUTPUT_DIRECTORY}/${_bundle_id}_fragments.cpp")

  add_custom_command(
    OUTPUT "${_bundle_bin}" "${_bundle_s}" "${_bundle_hpp}"
    COMMAND $<TARGET_FILE:cuvs_cutile_embed> "${_bundle_id}" "${_CUTILE_OUTPUT_DIRECTORY}"
            ${_bundle_cubins}
    DEPENDS cuvs_cutile_embed ${_bundle_cubins}
    COMMENT "Compressing cuTile ${_CUTILE_KERNEL_BASENAME} cubin bundle with zstd-22"
    VERBATIM
  )
  set_source_files_properties("${_bundle_hpp}" "${_bundle_s}" PROPERTIES GENERATED TRUE)
  set_source_files_properties("${_bundle_s}" PROPERTIES OBJECT_DEPENDS "${_bundle_bin}")

  set(bundle_header_file "${_bundle_id}.hpp")
  _cutile_fragment_tag_header_files(fragment_tag_header_files ${_CUTILE_FRAGMENT_TAG_HEADER_FILES})
  set(bundle_fragment_definitions "${_bundle_defs}")
  configure_file(
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/register_cutile_fragment.cpp.in" "${_bundle_cpp}" @ONLY
  )

  list(APPEND ${source_list_var} "${_bundle_hpp}" "${_bundle_s}" "${_bundle_cpp}")
  set(${source_list_var}
      "${${source_list_var}}"
      PARENT_SCOPE
  )
endfunction()
