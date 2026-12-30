# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

include_guard(GLOBAL)

include(${CMAKE_CURRENT_LIST_DIR}/compute_matrix_product.cmake)

function(_cuvs_jit_json_set_str_array spec_var key)
  set(_arr "[]")
  set(_idx 0)
  foreach(_item IN LISTS ARGN)
    string(JSON _arr SET "${_arr}" "${_idx}" "\"${_item}\"")
    math(EXPR _idx "${_idx} + 1")
  endforeach()
  string(JSON _updated SET "${${spec_var}}" "${key}" "${_arr}")
  set(${spec_var}
      "${_updated}"
      PARENT_SCOPE
  )
endfunction()

# Configure distinct-symbol TU batching for the immediately following generate_jit_lto_kernels()
# registration call. Options are consumed and reset by that call.
function(cuvs_set_next_jit_lto_batch)
  set(options)
  set(one_value MAX_SIZE)
  set(multi_value SYMBOL_KEYS GROUP_BY)
  cmake_parse_arguments(_BAT "${options}" "${one_value}" "${multi_value}" ${ARGN})
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_SYMBOL_KEYS "${_BAT_SYMBOL_KEYS}")
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_GROUP_BY "${_BAT_GROUP_BY}")
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_MAX_SIZE "${_BAT_MAX_SIZE}")
endfunction()

# Override rtcx's generate_jit_lto_kernels() within cuVS so all 56 call sites stay unchanged while
# registering families for batched codegen and direct nvcc --fatbin custom commands.
function(generate_jit_lto_kernels source_list_var)
  set(options)
  set(one_value NAME_FORMAT MATRIX_JSON_FILE KERNEL_INPUT_FILE FRAGMENT_TAG_FORMAT OUTPUT_DIRECTORY)
  set(multi_value KERNEL_LINK_LIBRARIES FRAGMENT_TAG_HEADER_FILES KERNEL_EXTRA_COMPILE_OPTIONS)

  cmake_parse_arguments(_JIT "${options}" "${one_value}" "${multi_value}" ${ARGN})

  get_property(_next_sym GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_SYMBOL_KEYS)
  get_property(_next_grp GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_GROUP_BY)
  get_property(_next_max GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_MAX_SIZE)
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_SYMBOL_KEYS "")
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_GROUP_BY "")
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_NEXT_MAX_SIZE "")

  if(NOT _JIT_MATRIX_JSON_FILE)
    message(FATAL_ERROR "generate_jit_lto_kernels: MATRIX_JSON_FILE is required")
  endif()
  if(NOT _JIT_KERNEL_INPUT_FILE)
    message(FATAL_ERROR "generate_jit_lto_kernels: KERNEL_INPUT_FILE is required")
  endif()

  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS "${_JIT_MATRIX_JSON_FILE}" "${_JIT_KERNEL_INPUT_FILE}"
  )

  set(_spec "{}")
  string(JSON _spec SET "${_spec}" name_format "\"${_JIT_NAME_FORMAT}\"")
  string(JSON _spec SET "${_spec}" matrix_json_file "\"${_JIT_MATRIX_JSON_FILE}\"")
  string(JSON _spec SET "${_spec}" kernel_input_file "\"${_JIT_KERNEL_INPUT_FILE}\"")
  string(JSON _spec SET "${_spec}" fragment_tag_format "\"${_JIT_FRAGMENT_TAG_FORMAT}\"")
  string(JSON _spec SET "${_spec}" output_directory "\"${_JIT_OUTPUT_DIRECTORY}\"")

  if(_next_max)
    string(JSON _spec SET "${_spec}" batch_max_size "${_next_max}")
  endif()

  _cuvs_jit_json_set_str_array(_spec fragment_tag_header_files ${_JIT_FRAGMENT_TAG_HEADER_FILES})
  _cuvs_jit_json_set_str_array(_spec extra_compile_options ${_JIT_KERNEL_EXTRA_COMPILE_OPTIONS})
  _cuvs_jit_json_set_str_array(_spec batch_symbol_keys ${_next_sym})
  _cuvs_jit_json_set_str_array(_spec batch_group_by ${_next_grp})

  set_property(GLOBAL APPEND PROPERTY CUVS_JIT_LTO_SPECS "${_spec}")
endfunction()

function(_cuvs_jit_collect_config_cuda_flags out_var)
  set(_cfg_flags_expr)
  set(_cfg_pairs "RELEASE:Release" "DEBUG:Debug" "RELWITHDEBINFO:RelWithDebInfo"
                 "MINSIZEREL:MinSizeRel"
  )
  foreach(_pair IN LISTS _cfg_pairs)
    string(REPLACE ":" ";" _parts "${_pair}")
    list(GET _parts 0 _cfg_upper)
    list(GET _parts 1 _cfg_name)
    if(CMAKE_CUDA_FLAGS_${_cfg_upper})
      separate_arguments(_cfg_list UNIX_COMMAND "${CMAKE_CUDA_FLAGS_${_cfg_upper}}")
      string(JOIN "$<SEMICOLON>" _cfg_joined ${_cfg_list})
      list(APPEND _cfg_flags_expr "$<$<CONFIG:${_cfg_name}>:${_cfg_joined}>")
    endif()
  endforeach()
  set(${out_var}
      "${_cfg_flags_expr}"
      PARENT_SCOPE
  )
endfunction()

function(_cuvs_jit_build_nvcc_args lto_arch_num out_prefix out_sys_inc out_base_flags)
  set(_prefix)
  if(CMAKE_CUDA_COMPILER_LAUNCHER)
    list(APPEND _prefix ${CMAKE_CUDA_COMPILER_LAUNCHER})
  endif()
  list(APPEND _prefix "${CMAKE_CUDA_COMPILER}" -forward-unknown-to-host-compiler)
  if(CMAKE_CUDA_HOST_COMPILER)
    list(APPEND _prefix "-ccbin=${CMAKE_CUDA_HOST_COMPILER}")
  elseif(CMAKE_CXX_COMPILER AND NOT "$ENV{NVCC_PREPEND_FLAGS}" MATCHES "-ccbin")
    list(APPEND _prefix "-ccbin=${CMAKE_CXX_COMPILER}")
  endif()

  _cuvs_jit_collect_config_cuda_flags(_cfg_flags_expr)
  set(_global_cuda_flags)
  if(CMAKE_CUDA_FLAGS)
    separate_arguments(_global_cuda_flags UNIX_COMMAND "${CMAKE_CUDA_FLAGS}")
  endif()

  set(_sys_inc_dirs ${CUDAToolkit_INCLUDE_DIRS})
  foreach(_inc IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${_inc}/cccl")
      list(APPEND _sys_inc_dirs "${_inc}/cccl")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _sys_inc_dirs)
  set(_sys_includes)
  foreach(_inc IN LISTS _sys_inc_dirs)
    list(APPEND _sys_includes -isystem "${_inc}")
  endforeach()

  set(_extra_cuda_flags ${ARGN})
  list(REMOVE_ITEM _extra_cuda_flags --compress-mode=size)
  set(_base_flags
      ${_global_cuda_flags}
      ${_cfg_flags_expr}
      -std=c++20
      "--generate-code=arch=compute_${lto_arch_num},code=[lto_${lto_arch_num}]"
      -Xcompiler=-fPIC
      -Xfatbin=--compress-all
      --compress-mode=size
      ${_extra_cuda_flags}
  )

  set(${out_prefix}
      "${_prefix}"
      PARENT_SCOPE
  )
  set(${out_sys_inc}
      "${_sys_includes}"
      PARENT_SCOPE
  )
  set(${out_base_flags}
      "${_base_flags}"
      PARENT_SCOPE
  )
endfunction()

# Emit direct add_custom_command(.cu -> .fatbin) rules and batched .incbin registration sources for
# all families registered via cuvs_register_jit_lto_kernels().
function(cuvs_finalize_jit_lto_kernels out_sources_var)
  set(options)
  set(one_value TARGET_ARCHITECTURE OUTPUT_DIRECTORY BATCH_REG_SIZE)
  set(multi_value LINK_LIBRARIES CUDA_FLAGS INCLUDE_SCAN_DIRS)

  cmake_parse_arguments(_FIN "${options}" "${one_value}" "${multi_value}" ${ARGN})

  if(NOT _FIN_BATCH_REG_SIZE)
    set(_FIN_BATCH_REG_SIZE 64)
  endif()

  get_property(_specs GLOBAL PROPERTY CUVS_JIT_LTO_SPECS)
  set_property(GLOBAL PROPERTY CUVS_JIT_LTO_SPECS "")

  if(NOT _specs)
    set(${out_sources_var}
        ""
        PARENT_SCOPE
    )
    return()
  endif()

  string(REGEX MATCH "^[0-9]+" _lto_arch_num "${_FIN_TARGET_ARCHITECTURE}")
  if(NOT _lto_arch_num)
    message(
      FATAL_ERROR
        "cuvs_finalize_jit_lto_kernels: invalid TARGET_ARCHITECTURE '${_FIN_TARGET_ARCHITECTURE}'"
    )
  endif()

  find_package(CUDAToolkit REQUIRED)
  cuvs_find_build_python(_jit_python)
  file(MAKE_DIRECTORY "${_FIN_OUTPUT_DIRECTORY}")

  # Never-built OBJECT target so CMake resolves transitive usage requirements via TARGET_PROPERTY.
  set(_props_stub "${_FIN_OUTPUT_DIRECTORY}/_jit_lto_props_stub.cpp")
  if(NOT EXISTS "${_props_stub}")
    file(WRITE "${_props_stub}" "// Unused stub for CMake transitive property evaluation.\n")
  endif()
  if(NOT TARGET _cuvs_jit_lto_compile_props)
    add_library(_cuvs_jit_lto_compile_props OBJECT EXCLUDE_FROM_ALL "${_props_stub}")
    target_link_libraries(_cuvs_jit_lto_compile_props PRIVATE ${_FIN_LINK_LIBRARIES})
  endif()

  _cuvs_jit_build_nvcc_args(
    "${_lto_arch_num}" _cuvs_jit_nvcc_prefix _cuvs_jit_nvcc_sys_includes _cuvs_jit_nvcc_base_flags
    ${_FIN_CUDA_FLAGS}
  )

  set(_cuvs_jit_nvcc_defines
      "$<$<BOOL:$<TARGET_PROPERTY:_cuvs_jit_lto_compile_props,COMPILE_DEFINITIONS>>:-D$<JOIN:$<REMOVE_DUPLICATES:$<TARGET_PROPERTY:_cuvs_jit_lto_compile_props,COMPILE_DEFINITIONS>>,$<SEMICOLON>-D>>"
  )
  set(_cuvs_jit_nvcc_includes
      "$<$<BOOL:$<TARGET_PROPERTY:_cuvs_jit_lto_compile_props,INCLUDE_DIRECTORIES>>:-I$<JOIN:$<REMOVE_DUPLICATES:$<TARGET_PROPERTY:_cuvs_jit_lto_compile_props,INCLUDE_DIRECTORIES>>,$<SEMICOLON>-I>>"
  )

  string(JOIN ",\n" _specs_joined ${_specs})
  set(_specs_file "${_FIN_OUTPUT_DIRECTORY}/jit_lto_specs.json")
  file(WRITE "${_specs_file}" "[\n${_specs_joined}\n]\n")

  set(_manifest_file "${_FIN_OUTPUT_DIRECTORY}/jit_lto_manifest.cmake")
  set(_embed_script "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/embed_jit_lto_fatbin_batch.cmake")

  set(_scan_dir_args)
  foreach(_d IN LISTS _FIN_INCLUDE_SCAN_DIRS)
    list(APPEND _scan_dir_args --include-scan-dir "${_d}")
  endforeach()

  set_property(
    DIRECTORY
    APPEND
    PROPERTY CMAKE_CONFIGURE_DEPENDS
             "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_jit_lto_kernels.py" "${_embed_script}"
  )

  execute_process(
    COMMAND
      "${_jit_python}" "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_jit_lto_kernels.py" --specs-json
      "${_specs_file}" --output-dir "${_FIN_OUTPUT_DIRECTORY}" --manifest-out "${_manifest_file}"
      --embed-script "${_embed_script}" --batch-reg-size "${_FIN_BATCH_REG_SIZE}" ${_scan_dir_args}
    RESULT_VARIABLE _gen_result
    ERROR_VARIABLE _gen_error
  )
  if(NOT _gen_result EQUAL 0)
    message(FATAL_ERROR "Failed to generate JIT-LTO kernel manifest:\n${_gen_error}")
  endif()

  set(_cuvs_jit_lto_generated_sources)
  include("${_manifest_file}")

  set(${out_sources_var}
      "${_cuvs_jit_lto_generated_sources}"
      PARENT_SCOPE
  )
endfunction()
