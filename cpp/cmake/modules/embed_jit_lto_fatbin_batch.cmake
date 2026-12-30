# =============================================================================
# cmake-format: off
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# cmake-format: on
# =============================================================================

# Build-time script invoked via `cmake -P` to embed a batch of already-compressed JIT-LTO .fatbin
# files into a single ELF assembly object via .incbin and emit a matching constexpr size header.
#
# Expected -D variables: BATCH_LIST_FILE : newline-separated list of
# "<symbol_name>;<abs_fatbin_path>" lines OUT_ASM         : output .s assembly file path OUT_HPP :
# output _sizes.hpp C++ header path

if(NOT DEFINED BATCH_LIST_FILE
   OR NOT DEFINED OUT_ASM
   OR NOT DEFINED OUT_HPP
)
  message(FATAL_ERROR "embed_jit_lto_fatbin_batch.cmake requires BATCH_LIST_FILE, OUT_ASM, OUT_HPP")
endif()

file(STRINGS "${BATCH_LIST_FILE}" _entries)

set(_asm_text ".section .rodata\n")
set(_hpp_text
    "// Auto-generated JIT-LTO fatbin batch sizes\n#pragma once\n\n#include <cstddef>\n#include <cstdint>\n\n"
)

foreach(_entry IN LISTS _entries)
  string(REPLACE ";" ";" _parts "${_entry}")
  list(GET _parts 0 _sym)
  list(GET _parts 1 _fatbin)

  if(NOT EXISTS "${_fatbin}")
    message(FATAL_ERROR "Missing fatbin file: ${_fatbin}")
  endif()

  file(SIZE "${_fatbin}" _sz)

  string(APPEND _asm_text ".balign 16\n" ".globl ${_sym}\n" ".hidden ${_sym}\n" "${_sym}:\n"
         ".incbin \"${_fatbin}\"\n"
  )
  string(APPEND _hpp_text "extern \"C\" const uint8_t ${_sym}[];\n"
         "inline constexpr size_t ${_sym}_len = ${_sz}ULL;\n"
  )
endforeach()

string(APPEND _asm_text ".section .note.GNU-stack,\"\",@progbits\n")

file(WRITE "${OUT_ASM}" "${_asm_text}")
file(WRITE "${OUT_HPP}" "${_hpp_text}")
